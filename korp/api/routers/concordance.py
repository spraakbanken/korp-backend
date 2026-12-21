"""Router for concordance search routes."""
import base64
import binascii
import dataclasses
import itertools
import os
import random
import re
import uuid
import zlib
from collections import defaultdict
from collections.abc import AsyncGenerator, Iterable, Sequence
from dataclasses import dataclass
from functools import partial
from logging import getLogger
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, Self, TypeAlias, cast

import anyio
import anyio.to_thread
from anyio import CapacityLimiter
from fastapi import APIRouter, Query
from pydantic import AfterValidator, BeforeValidator, Field, model_validator
from pydantic.json_schema import SkipJsonSchema

from korp import auth, caching, cqp, handler, query_translation, utils
from korp.api import params, schemas
from korp.api.requests import QueryRequestModel
from korp.config import settings
from korp.cqp import CQPParams
from korp.cwb import CWB
from korp.dependencies import AbortDep, AbortSignal, CtxDep, QueryCtxDep
from korp.handler import APIValidationError, api_handler
from korp.memcached import MemcachedSyncClient

if TYPE_CHECKING:
    import anyio.abc

logger = getLogger(__name__)

router = APIRouter(tags=["Concordance"])

MAX_PAGINATION_STATE_BYTES = 1024 * 1024

CONCORDANCE_DESCRIPTION = """Search for concordance lines in one or more corpora.

The route returns KWIC rows: each row contains the matching tokens, the requested left and right context, token
annotations selected through positional CWB attributes in `attributes`, optional structural annotations selected through
`struct_attributes`, and the match position inside the returned context. Each token has a `word` field and an
`attributes` object containing its other requested positional annotations; inline structural spans use `structs`.

Results are grouped by corpus and returned in `corpus_order`, whose order depends on `sort_corpora`. Sorting with `sort`
is done within each corpus, not globally across all selected corpora. Use `offset` and `limit` for pagination. The
response includes `total_hits`, a `hits_by_corpus` mapping, and a `pagination_state` value that can be sent back with
later pages of the same query to avoid recalculating hit distribution across corpora.

A corpus contributes zero hits if a query uses a search attribute that the corpus lacks.

Repeat the `cqp` parameter to run multiple queries in sequence, where each query is executed on the result of the
previous one. When multiple `cqp` parameters are used with the default `expand_prequeries=true`, the query also needs
`default_within` or per-corpus `within` values so intermediate results can be expanded to a structural context.

Context is controlled by `default_context`, or per corpus with `context`, `left_context`, and `right_context`. Use
`left_context` and `right_context` to request asymmetric context around the match. If only one side is specified, the
other uses `default_context`.

A context value can combine multiple limits using `/`, in which case the returned context is restricted by all
applicable limits. For example, `10 words/1 sentence` returns up to ten tokens on each side of the match without
extending beyond the matching sentence, while `3 line/1 sentence` limits the context to three lines within the matching
sentence. Limits can be specified in any order, but when combining only structural limits, preferably list the
smallest context first for better performance. If the corpus lacks the structure specified by the first limit, the
next limit whose structure is available in the corpus is used instead, or `10 words` if none of the specified
structures are available.

A structural limit may have no effect in passages where the corresponding annotation is absent. Character-based
context is not supported.

When `free_order=true`, token order in the CQP query does not matter. Each occurrence of a matched query token is
highlighted separately, and the row's `matches` list contains multiple match objects. Free-order searches require
`default_within` or `within`. Not all CQP queries support free-order searches; unsupported queries return an error.

When `stream=true`, this route emits `progress` events. Each event reports the number of completed and total work items,
along with the corpus whose processing just finished and the number of hits found in that corpus. If the requested
number of KWIC rows are reached before all corpora are processed, the stream will emit a partial result object
containing the requested `kwic` rows, and then continue to emit progress events while remaining corpora are processed.
Finally, the stream emits a second result object containing the remaining result values, including `total_hits` and
`hits_by_corpus`.

### Parallel corpora

To search aligned corpora, specify each base/aligned pair as `BASE|ALIGNED` in `corpora`. For example,
`corpora=mycorpus-swe|mycorpus-dan,mycorpus-swe|mycorpus-eng` searches the Swedish corpus with its Danish alignment and
then with its English alignment. Each entry describes exactly one pair; repeat the base corpus in another entry to
search another alignment.

Write the base-corpus query first. Introduce each aligned query with the Korp-specific marker
`:LINKED_CORPUS:<corpus ids>`, where `<corpus ids>` is one or more aligned corpus ids separated by `|`:

`[word="katt"] :LINKED_CORPUS:mycorpus-dan [word="kat"] :LINKED_CORPUS:mycorpus-eng [word="cat"]`

For each pair in `corpora`, Korp uses the base query and the aligned query whose marker includes that pair's aligned
corpus. Listing several corpus ids on one marker lets pairs that use the same aligned-language query share a clause,
for example `:LINKED_CORPUS:corpus-a-eng|corpus-b-eng [word="cat"]`.

The returned KWIC row has the `BASE|ALIGNED` pair in `corpus`. Its `tokens` contain the base-corpus context, while
`aligned` contains the aligned context keyed by aligned corpus id. Combined context limits trim the base-corpus
context only.

### Examples

Query `suc3` and return the first ten hits for `"och" [] [pos="NN"]`, including the `msd` and `lemma` annotations:

`/concordance?corpora=suc3&offset=0&limit=10&default_context=1+sentence&cqp="och"+[]+[pos="NN"]&attributes=msd,lemma`
"""

CONCORDANCE_SAMPLE_DESCRIPTION = """Do a random-sample concordance search.

This route has the same query language, context, and annotation parameters as `/concordance`, but it is optimized for
finding a random example. The selected corpora are shuffled, then searched one at a time until a hit is found.
Processing stops as soon as one corpus produces a hit, and no full hit count is calculated.

The search is always sorted randomly, so the `sort` parameter from `/concordance` is not exposed here. Provide
`random_seed` when you need reproducible sampling for the same corpus data and query parameters.

The response always contains a `kwic` list. Since the route stops at the first sampled hit, it does not return
`total_hits`, `hits_by_corpus`, or `pagination_state`; those fields would only describe the capped per-corpus sample
query, not the full set of selected corpora.

When `stream=true`, this route emits `progress` events for each corpus searched. As the route stops at the first corpus
with a hit, the result may be returned before every corpus is queried.
"""

# Corpus ids without duplicates in the order of the request; `ConcordanceRequest` sorts them according to
# `sort_corpora` and `CONCORDANCE_SORT_CORPORA_DEFAULT`
UnsortedCorporaParam: TypeAlias = Annotated[
    list[params.CorpusId],
    Query(
        description=(
            "Corpus ids to query. Corpus ids are case-insensitive and normalized to lowercase. Duplicates are removed. "
            "Whether the results follow the sorted order of the corpora or their order in the request depends on "
            "`sort_corpora`."
        ),
        examples=[["romi", "suc3"]],
        min_length=1,
    ),
    BeforeValidator(utils.split_csv),
    AfterValidator(lambda v: list(dict.fromkeys(utils.normalize_corpus_id(x) for x in v))),
]

SortCorporaParam: TypeAlias = Annotated[
    bool | SkipJsonSchema[None],
    Query(
        description=(
            "Whether the KWIC rows, `corpus_order`, `hits_by_corpus` and the `corpora` list of the initial progress "
            "event follow the sorted order of `corpora` (`true`) or their order in the request (`false`). The order "
            "also determines which hits a page selected with `offset` and `limit` contains. Unrelated to the `sort` "
            "parameter. If omitted, the server setting `CONCORDANCE_SORT_CORPORA_DEFAULT` (`true` by default) is "
            "used. Clients that depend on the order should send `sort_corpora` explicitly. Duplicate corpora are "
            "always removed."
        ),
    ),
]

LeftContextParam: TypeAlias = Annotated[
    list[params.CorpusContext] | SkipJsonSchema[None],
    Query(
        description=(
            "Left-side context to show for specific corpora, overriding `default_context` and `context`. "
            "Each value uses `CORPUS:<context>`, where `<context>` is as in `default_context`, for example "
            "`suc3:5 words` or `romi:2 sentence/1 paragraph`."
        ),
        examples=[["suc3:5 words", "romi:1 sentence"], ["romi:2 sentence/1 paragraph"]],
    ),
    BeforeValidator(utils.split_csv),
]

RightContextParam: TypeAlias = Annotated[
    list[params.CorpusContext] | SkipJsonSchema[None],
    Query(
        description=(
            "Right-side context to show for specific corpora, overriding `default_context` and `context`. "
            "Each value uses `CORPUS:<context>`, where `<context>` is as in `default_context`, for example "
            "`suc3:5 words` or `romi:2 sentence/1 paragraph`."
        ),
        examples=[["suc3:5 words", "romi:1 sentence"], ["romi:2 sentence/1 paragraph"]],
    ),
    BeforeValidator(utils.split_csv),
]

FreeOrderParam: TypeAlias = Annotated[
    bool,
    Query(
        description=(
            "When `true`, the order of tokens in the CQP query does not matter. Each occurrence of a matched query "
            "token is highlighted separately, and the row's `matches` list contains multiple match objects. Free-order "
            "searches require `default_within` or `within`. Not all CQP queries support free-order searches; "
            "unsupported queries return an error."
        )
    ),
]

PaginationStateParam: TypeAlias = Annotated[
    str | SkipJsonSchema[None],
    Query(
        description=(
            "The `pagination_state` value returned by an earlier page of the same query. Pass it back unchanged when "
            "requesting later pages to reuse cached hit-distribution data across corpora."
        )
    ),
]

RandomSeedParam: TypeAlias = Annotated[
    int | SkipJsonSchema[None],
    Query(
        description=(
            "Numerical seed for reproducible random ordering. Used with `sort=random` on `/concordance`, and for "
            "sampling order on `/concordance/sample` when provided."
        ),
        examples=[984326587],
    ),
]

AttributesParam: TypeAlias = Annotated[
    Sequence[params.Attribute],
    Query(
        description=(
            "CWB attributes to include with each returned token. Positional attributes "
            "represent token annotations; structural attributes requested here are returned as inline structural "
            "annotations. `word` is always included, even when it is not listed."
        ),
        examples=[["word"], ["msd", "lemma"]],
    ),
    BeforeValidator(utils.split_csv),
]

StructAttributesParam: TypeAlias = Annotated[
    Sequence[params.Attribute] | SkipJsonSchema[None],
    Query(
        description=(
            "Structural CWB attributes (usually sentence or document annotations) to include "
            "for each KWIC row. These are returned in the row-level `structs` object when available."
        ),
        examples=[["text_author", "text_title"]],
    ),
    BeforeValidator(utils.split_csv),
]

SortParam: TypeAlias = Annotated[
    Literal["keyword", "left", "right", "random"] | params.Attribute | SkipJsonSchema[None],
    Query(
        description="Sorting method for returned rows. Sorting is per corpus, never across corpora.\n\n"
        "The available options are:\n\n"
        "- `keyword` - Sort by match\n"
        "- `left` - Sort by left context\n"
        "- `right` - Sort by right context\n"
        "- `random` - Random order\n"
        "- Any positional attribute - Sort by given attribute\n\n"
        "It is not possible to sort by structural CWB attributes.\n\n"
        "By default, results are returned in corpus order."
    ),
]

OffsetParam: TypeAlias = Annotated[
    int,
    Query(description="Number of matching rows to skip before returning results.", ge=0, examples=[0]),
]

LimitParam: TypeAlias = Annotated[
    int,
    Query(description="Maximum number of matching rows to return.", ge=1, examples=[10]),
]

MaxHitsPerCorpusParam: TypeAlias = Annotated[
    int | SkipJsonSchema[None],
    Query(
        description=(
            "Maximum number of hits to consider per corpus before pagination. Use this to cap expensive searches; "
            "when it is set, `total_hits` and `hits_by_corpus` describe the capped result, not necessarily the full "
            "corpus hit "
            "count."
        ),
        examples=[25],
    ),
]


class ConcordanceRequest(query_translation.SearchQueryRequest):
    """Request for a concordance search."""

    json_array_fields = frozenset(
        {
            "corpora",
            "cqp_query",
            "query",
            "query_language",
            "attributes",
            "struct_attributes",
            "within",
            "context",
            "left_context",
            "right_context",
        }
    )
    json_array_fields_allowing_commas = frozenset({"cqp_query", "query", "query_language"})

    corpora: UnsortedCorporaParam
    sort_corpora: SortCorporaParam = None
    offset: OffsetParam = 0
    limit: LimitParam = 10
    attributes: AttributesParam = ("word",)
    struct_attributes: StructAttributesParam = None
    max_hits_per_corpus: MaxHitsPerCorpusParam = None
    sort: SortParam = None
    random_seed: RandomSeedParam = None
    free_order: FreeOrderParam = False
    within: params.WithinParam = None
    default_within: params.DefaultWithinParam = None
    default_context: params.DefaultContextParam = "10 words"
    left_context: LeftContextParam = None
    right_context: RightContextParam = None
    context: params.ContextParam = None
    expand_prequeries: params.ExpandPrequeriesParam = True
    pagination_state: PaginationStateParam = None

    @model_validator(mode="after")
    def apply_sort_corpora(self) -> Self:
        """Sort `corpora` if `sort_corpora` is true, or if it is omitted and `CONCORDANCE_SORT_CORPORA_DEFAULT` is true.

        Returns:
            The request with `corpora` possibly sorted.
        """
        sort_corpora = settings.CONCORDANCE_SORT_CORPORA_DEFAULT if self.sort_corpora is None else self.sort_corpora
        if sort_corpora:
            self.corpora = sorted(self.corpora)
        return self


class ConcordanceSampleRequest(query_translation.SearchQueryRequest):
    """Request for a random concordance sample."""

    json_array_fields = frozenset(
        {
            "corpora",
            "cqp_query",
            "query",
            "query_language",
            "attributes",
            "struct_attributes",
            "within",
            "context",
            "left_context",
            "right_context",
        }
    )
    json_array_fields_allowing_commas = frozenset({"cqp_query", "query", "query_language"})

    corpora: params.CorporaParam
    attributes: AttributesParam = ("word",)
    struct_attributes: StructAttributesParam = ()
    random_seed: RandomSeedParam = None
    free_order: FreeOrderParam = False
    within: params.WithinParam = None
    default_within: params.DefaultWithinParam = None
    context: params.ContextParam = None
    default_context: params.DefaultContextParam = "10 words"
    left_context: LeftContextParam = None
    right_context: RightContextParam = None
    expand_prequeries: params.ExpandPrequeriesParam = True


class ConcordanceQuery(QueryRequestModel, ConcordanceRequest):
    """GET query for a concordance search."""

    csv_fields = ConcordanceRequest.json_array_fields - ConcordanceRequest.json_array_fields_allowing_commas


class ConcordanceSampleQuery(QueryRequestModel, ConcordanceSampleRequest):
    """GET query for a random concordance sample."""

    csv_fields = ConcordanceSampleRequest.json_array_fields - ConcordanceSampleRequest.json_array_fields_allowing_commas


class Match(schemas.ResponseModel):
    """Match position in a KWIC row."""

    start: int = Field(..., description="Start token offset of the match within the returned context.", examples=[5])
    end: int = Field(
        ...,
        description="End token offset of the match within the returned context. The end offset is exclusive.",
        examples=[6],
    )
    position: int | SkipJsonSchema[None] = Field(
        None, description="Global corpus position of the first matched token.", examples=[73648]
    )


class TokenStructs(schemas.ResponseModel):
    """Structural spans opening or closing at a token."""

    open: list[dict[str, dict[str, str]]] | SkipJsonSchema[None] = Field(
        None,
        description=(
            "Spans starting at this token, in opening order. Each item maps a structure name to its annotations; "
            "the annotation object is empty for a structure without values."
        ),
        examples=[[{"sentence": {"id": "s1"}}, {"phrase": {}}]],
    )
    close: list[str] | SkipJsonSchema[None] = Field(
        None,
        description="Names of spans ending at this token, in closing order.",
        examples=[["phrase", "sentence"]],
    )


class Token(schemas.ResponseModel):
    """Token and its requested annotations."""

    word: str | None = Field(
        ...,
        description="The token text. This can be `null` if the corpus stores the token value as undefined.",
        examples=["cat"],
    )
    attributes: dict[str, str | None] = Field(
        ...,
        description=(
            "Requested positional annotations other than `word`, keyed by CWB attribute name. "
            "Undefined values are `null`; the object is empty when no additional positional attributes are requested."
        ),
        examples=[{"lemma": "cat", "pos": "NN"}],
    )
    structs: TokenStructs | SkipJsonSchema[None] = Field(
        None,
        description=(
            "Structural annotations whose span starts or ends at this token, included when the corresponding "
            "structural CWB attributes are requested with `attributes` rather than `struct_attributes`."
        ),
        examples=[{"open": [{"sentence": {"id": "s1"}}], "close": ["sentence"]}],
    )


class KWICRow(schemas.ResponseModel):
    """A single concordance row."""

    corpus: str = Field(..., description="Corpus that produced this KWIC row.", examples=["suc3"])
    matches: list[Match] = Field(
        ...,
        description=(
            "Match positions in the returned context. Ordered searches contain one match object; free-order searches "
            "contain one object per highlighted token."
        ),
    )
    structs: dict[str, str | None] | SkipJsonSchema[None] = Field(
        None,
        description="Structural annotations requested with `struct_attributes`.",
        examples=[{"text_author": "Söderberg, Hjalmar", "text_title": "Doktor Glas"}],
    )
    tokens: list[Token] = Field(
        ..., description="Tokens in the returned context with requested positional annotations."
    )
    aligned: dict[str, list[Token]] | SkipJsonSchema[None] = Field(
        None,
        description="Aligned corpus context keyed by aligned corpus id, included for parallel-corpus results.",
    )


class ConcordanceResponse(schemas.CommonResponse):
    """Response model for `/concordance` route."""

    total_hits: int = Field(..., description="Total number of hits across all selected corpora.", examples=[1422])
    hits_by_corpus: dict[str, int] = Field(
        ...,
        description="Number of hits grouped by corpus, in the order of `corpus_order`.",
        examples=[{"romi": 1135, "suc3": 287}],
    )
    corpus_order: list[str] = Field(
        ...,
        description=(
            "Order in which corpora are represented in the grouped result: the requested corpora without duplicates, "
            "in the order selected by `sort_corpora`."
        ),
        examples=[["romi", "suc3"]],
    )
    kwic: list[KWICRow] = Field(..., description="Returned KWIC rows for the requested page.")
    pagination_state: str = Field(
        ...,
        description=(
            "Compact hit-distribution data for this query. Submit this value as the `pagination_state` parameter when "
            "requesting another page with the same corpus, CQP, `within`, `max_hits_per_corpus`, and `free_order` "
            "settings."
        ),
        examples=[
            "eJwdxsERgCAMBMCWwnEY0Ap8OM7YAUlI_yXouK-tUV0NBKw0j8wNQ4tQJ9kXxupZWqX5RLJ0CafICvONYRE4nvs6d3T--QZ9AbXiFqk="
        ],
    )


class ConcordanceSampleResponse(schemas.CommonResponse):
    """Response model for `/concordance/sample` route."""

    corpus_order: list[str] | SkipJsonSchema[None] = Field(
        None, description="Corpus that produced the sample hit, included when a hit is found."
    )
    kwic: list[KWICRow] = Field(..., description="Sample KWIC row if a hit is found, otherwise an empty list.")


# Context units that CQP interprets as words or characters; other units are structural attributes
_WORD_UNITS = frozenset({"word", "words"})
_CHARACTER_UNITS = frozenset({"char", "chars", "character", "characters"})


@dataclass(frozen=True)
class ContextLimit:
    """A context part of a combined context value, applied to the KWIC rows after CQP.

    `unit` is `"words"` for a word context and otherwise the name of a structural attribute as given, such as `sentence`
    or `text_section`. A structural limit of `count` keeps the structure containing the match and `count - 1`
    structures on that side of it. `count` is at least 1.
    """

    count: int
    unit: str


ContextLimits: TypeAlias = tuple[ContextLimit, ...]


def split_context(value: str) -> tuple[str, ContextLimits]:
    """Split context `value` into the context part for CQP and the limits applied after CQP.

    A combined value has several parts `<count> <unit>` separated by `/`, in any order. Each part limits the context,
    so the result is the context within all of them. Of the parts with the same unit, only the smallest is kept. CQP
    gets the part measured in words, such as `10 words`, whose length is known in advance, or the first part if there
    is none, so the smallest part should then come first. If a part has a count of 0, CQP gets `0 words` and there are
    no limits. A value with a single part is returned as is, with no limits.

    Character-based contexts, such as `20 chars`, are rejected in both single and combined values: CQP cuts them in
    the middle of words and structure tags, so their KWIC rows cannot be parsed reliably.

    Args:
        value: Context value, such as `10 words` or `3 line/1 sentence`.

    Returns:
        A tuple of the context value for CQP and the other parts as limits.

    Raises:
        ValueError: If a part is in characters.
    """
    parts = [part.strip() for part in value.split("/")]
    if any(part.split()[-1].lower() in _CHARACTER_UNITS for part in parts if part):
        raise ValueError(f"Character-based contexts are not supported: '{value}'")
    if len(parts) == 1:
        return value, ()

    # The smallest limit of each unit, in the order of the first part with the unit
    limits: dict[str, ContextLimit] = {}
    for part in parts:
        count_str, unit = part.split()
        count = int(count_str)
        if unit.lower() in _WORD_UNITS:
            unit = "words"
        if unit not in limits or count < limits[unit].count:
            limits[unit] = ContextLimit(count, unit)

    if any(limit.count == 0 for limit in limits.values()):
        # CQP gives no context for 0 words, but for 0 of a structure, it may give 20 words
        return "0 words", ()
    # The part in words, or else the first part
    cqp_limit = limits.pop("words") if "words" in limits else limits.pop(next(iter(limits)))
    return f"{cqp_limit.count} {cqp_limit.unit}", tuple(limits.values())


# The context for CQP for a corpus that lacks the units of all the parts of a context value
_FALLBACK_CONTEXT = "10 words"


def _is_context_unit(unit: str, corpus_attrs: dict[str, list[str]]) -> bool:
    """Return whether CQP can use `unit` as a context unit for a corpus.

    CQP accepts words and the structural and alignment attributes of the corpus. For any other unit, it silently gives
    25 characters of context, which `query_parse_lines` cannot parse reliably.

    An alignment attribute works only as the context for CQP: as a limit, it is ignored, because the rows do not show
    the boundaries of the alignment beads. So `1 sentence/1 b` gives the context of `1 sentence`, and `1 b/1 sentence`
    that of the alignment bead, trimmed to the sentence.

    Args:
        unit: The unit of a context value, such as `sentence` or `words`.
        corpus_attrs: The attributes of the corpus by type, as returned by `CWB.read_attributes`.

    Returns:
        True if CQP can use `unit` as a context unit.
    """
    return unit.lower() in _WORD_UNITS or unit in corpus_attrs["s"] or unit in corpus_attrs["a"]


def _available_context(
    cqp_context: str, limits: ContextLimits, corpus_attrs: dict[str, list[str]]
) -> tuple[str, ContextLimits]:
    """Return the context for CQP and the limits of one side of the context, with a unit that the corpus has for CQP.

    If the corpus lacks the unit of `cqp_context`, the first limit whose unit the corpus has becomes the context for
    CQP instead, and it is removed from the limits. If there is none, the context for CQP is `_FALLBACK_CONTEXT`.

    Args:
        cqp_context: The context for CQP, such as `1 sentence`.
        limits: The context limits of the side.
        corpus_attrs: The attributes of the corpus by type, as returned by `CWB.read_attributes`.

    Returns:
        A tuple of the context for CQP and the limits, unchanged if `cqp_context` is empty or the corpus has its unit.
    """
    count_and_unit = cqp_context.split()
    if not count_and_unit or _is_context_unit(count_and_unit[-1], corpus_attrs):
        return cqp_context, limits
    for i, limit in enumerate(limits):
        if _is_context_unit(limit.unit, corpus_attrs):
            return f"{limit.count} {limit.unit}", (*limits[:i], *limits[i + 1 :])
    return _FALLBACK_CONTEXT, limits


@dataclass
class ConcordanceParameters:
    """Parameters for concordance routes, parsed and validated."""

    corpora: list[str]
    cqp_query: list[str]
    start: int = 0
    end: int = 9
    attributes: set[str] = dataclasses.field(default_factory=lambda: {"word"})
    struct_attributes: set[str] = dataclasses.field(default_factory=set)
    max_hits_per_corpus: int | None = None
    sort: str | None = None
    random_seed: int | None = None
    free_order: bool = False
    within: dict[str, str | None] = dataclasses.field(default_factory=dict)
    default_within: str | None = None
    # Context values for CQP by corpus: one for both sides, or left and right
    context: defaultdict[str, tuple[str, ...]] = dataclasses.field(default_factory=lambda: defaultdict(tuple))
    # Limits of combined context values by corpus, for the left and right side
    context_limits: defaultdict[str, tuple[ContextLimits, ContextLimits]] = dataclasses.field(
        default_factory=lambda: defaultdict(lambda: ((), ()))
    )
    default_context: str | None = None
    expand_prequeries: bool = True
    pagination_state: str | None = None

    def context_limit_units(self, corpus: str) -> set[str]:
        """Return the units of the context limits of `corpus` other than words.

        The units should be structures, but they may also be positional attributes, alignment attributes or missing from
        the corpus: `query_parse_lines` ignores the limits of such units.

        Args:
            corpus: Name of the corpus being queried.

        Returns:
            The units of the left and right context limits.
        """
        left_limits, right_limits = self.context_limits[corpus]
        return {limit.unit for limit in (*left_limits, *right_limits) if limit.unit != "words"}

    def shown_attributes(self, corpus: str) -> set[str]:
        """Return the attributes for CQP to show for `corpus`: the requested ones and the units of its context limits.

        `query_corpus` shows these, so `query_parse_lines` must recognize all of them: a positional attribute that it
        does not expect would change the number of values in the tokens, so that the lines could not be parsed. It takes
        the positional attributes from this method and the structural attributes of the context limits from
        `context_limit_units`. An alignment attribute among the shown attributes makes CQP print the aligned rows of its
        corpus, which `query_parse_lines` leaves out unless `corpus` pairs it with the base corpus.

        Args:
            corpus: Name of the corpus being queried.

        Returns:
            The names of the positional, structural and alignment attributes to show.
        """
        return self.attributes | self.context_limit_units(corpus)

    def with_available_context(self, corpus: str, corpus_attrs: dict[str, list[str]]) -> Self | None:
        """Return a copy whose context for `corpus` has units that the corpus has for CQP, if needed.

        The context of each side is changed by `_available_context`. The copy is made instead of changing these
        parameters, as they are shared by the queries of all the corpora.

        Args:
            corpus: Name of the corpus being queried.
            corpus_attrs: The attributes of the (base) corpus by type, as returned by `CWB.read_attributes`.

        Returns:
            The copy, or `None` if `corpus` has no context value or the corpus has the units of the context for CQP on
            both sides.
        """
        context = self.context[corpus]
        if not context:
            return None
        sides = list(zip((context[0], context[-1]), self.context_limits[corpus], strict=True))
        available = [_available_context(cqp_context, limits, corpus_attrs) for cqp_context, limits in sides]
        if available == sides:
            return None
        (left_context, left_limits), (right_context, right_limits) = available
        new_context = defaultdict(self.context.default_factory, self.context)
        # A single value has the same limits on both sides, so the left context is also the right one
        new_context[corpus] = (left_context,) if len(context) == 1 else (left_context, right_context)
        new_limits = defaultdict(self.context_limits.default_factory, self.context_limits)
        new_limits[corpus] = (left_limits, right_limits)
        return dataclasses.replace(self, context=new_context, context_limits=new_limits)

    def printed_struct_attributes(self) -> list[str]:
        """Return the structural attributes `struct_attributes` in a fixed order, for CQP's option `PrintStructures`.

        CQP prints their values in this order, so `query_parse_lines` uses it to parse them.

        Returns:
            The names of the structural attributes, sorted.
        """
        return sorted(self.struct_attributes)


def _end_from_offset_limit(offset: int, limit: int) -> int:
    """Return the legacy inclusive end index for CQP pagination."""
    return offset + limit - 1


def parse_parameters(
    corpora: list[str],
    cqp_query: list[str],
    offset: int,
    limit: int,
    attributes: Sequence[str],
    struct_attributes: Sequence[str] | None,
    max_hits_per_corpus: int | None = None,
    sort: str | None = None,
    random_seed: int | None = None,
    free_order: bool = False,
    within: Sequence[str] | None = None,
    default_within: str | None = None,
    context: Sequence[str] | None = None,
    default_context: str | None = None,
    left_context: Sequence[str] | None = None,
    right_context: Sequence[str] | None = None,
    expand_prequeries: bool = True,
    pagination_state: str | None = None,
) -> ConcordanceParameters:
    """Parse and validate concordance parameters.

    Each context specification may combine several context parts with `/`: `split_context` splits it into the
    context for CQP and the context limits applied after CQP.

    Args:
        corpora: List of corpora to query.
        cqp_query: List of CQP query strings.
        offset: Number of rows to skip.
        limit: Maximum number of rows to return.
        attributes: List of CWB attributes to include with the token results.
        struct_attributes: List of structural CWB attributes to include in the results.
        max_hits_per_corpus: Maximum number of results to return per corpus. With this enabled, the total number of
            results will be incorrect.
        sort: Sorting method for the results.
        random_seed: Random seed for random sorting.
        free_order: Whether to perform a free-order search.
        within: List of "within" specifications for each corpus.
        default_within: Default "within" specification if not provided for a corpus.
        context: List of context specifications for each corpus.
        default_context: Default context specification if not provided for a corpus.
        left_context: List of left context specifications for each corpus.
        right_context: List of right context specifications for each corpus.
        expand_prequeries: Whether to expand prequeries when multiple CQP queries are provided.
        pagination_state: Previously saved pagination state for caching purposes.

    Returns:
        A ConcordanceParameters object containing the parsed and validated parameters.

    Raises:
        APIValidationError: If any of the parameters are invalid.
    """
    corpora = corpora or []

    attributes_set = set(attributes)
    attributes_set.add("word")  # Always include word

    struct_attributes_set = set(struct_attributes) if struct_attributes else set()

    if settings.MAX_KWIC_ROWS and limit > settings.MAX_KWIC_ROWS:
        raise APIValidationError(f"At most {settings.MAX_KWIC_ROWS} KWIC rows can be returned per call.")

    try:
        within_dict = cqp.parse_within(within, default_within)
    except ValueError as exc:
        raise APIValidationError(str(exc)) from exc

    # Parse context/left_context/right_context/default_context
    try:
        default_cqp_context, default_limits = split_context(default_context or "")
    except ValueError as exc:
        raise APIValidationError(str(exc)) from exc
    context_dict: defaultdict[str, tuple[str, ...]] = defaultdict(lambda: (default_cqp_context,))
    context_limits: defaultdict[str, tuple[ContextLimits, ContextLimits]] = defaultdict(
        lambda: (default_limits, default_limits)
    )
    contexts: dict[str, dict[str, str]] = {}

    for context_type, context_pairs in {
        "left_context": left_context,
        "right_context": right_context,
        "context": context,
    }.items():
        if context_pairs:
            contexts[context_type] = {
                utils.normalize_corpus_id(context_corpus): value
                for context_corpus, value in (pair.split(":", 1) for pair in context_pairs)
            }
        else:
            contexts[context_type] = {}

    for context_corpus in {c for v in contexts.values() for c in v}:
        if context_corpus in contexts["left_context"] or context_corpus in contexts["right_context"]:
            context_values = (
                contexts["left_context"].get(context_corpus, default_context),
                contexts["right_context"].get(context_corpus, default_context),
            )
        else:
            context_values = (contexts["context"].get(context_corpus, default_context),)
        try:
            split_values = [split_context(value or "") for value in context_values]
        except ValueError as exc:
            raise APIValidationError(str(exc)) from exc
        context_dict[context_corpus] = tuple(cqp_context for cqp_context, _ in split_values)
        # The limits for the left and right side, which are the same for a single value
        context_limits[context_corpus] = (split_values[0][1], split_values[-1][1])

    cqp_query = [c.strip().removesuffix(";") for c in cqp_query]

    if len(cqp_query) > 1 and expand_prequeries and not all(within_dict[c] for c in corpora):
        raise APIValidationError("Multiple CQP queries requires 'within' or 'expand_prequeries=false'")

    return ConcordanceParameters(
        corpora=corpora,
        cqp_query=cqp_query,
        within=within_dict,
        start=offset,
        end=offset + limit - 1,
        attributes=attributes_set,
        struct_attributes=struct_attributes_set,
        max_hits_per_corpus=max_hits_per_corpus,
        sort=sort,
        random_seed=random_seed,
        free_order=free_order,
        default_within=default_within,
        default_context=default_context,
        context=context_dict,
        context_limits=context_limits,
        expand_prequeries=expand_prequeries,
        pagination_state=pagination_state,
    )


def _decode_pagination_state(value: str, corpora: list[str]) -> tuple[str, dict[str, int]]:
    """Decode a pagination state string into its checksum and per-corpus hit counts.

    Returns:
        The saved query checksum and per-corpus hit counts.

    Raises:
        ValueError: If the state is oversized or contains invalid hit counts.
    """
    # Base64 adds ~33% overhead, so be generous with the limit at this stage. The decoded data is checked below.
    if len(value) > 2 * MAX_PAGINATION_STATE_BYTES:
        raise ValueError("Pagination state is too large")
    encoded = "".join(value.replace("\\n", "\n").split())
    compressed = base64.b64decode(encoded, altchars=b"-_", validate=True)
    decompressor = zlib.decompressobj()
    decoded = decompressor.decompress(compressed, MAX_PAGINATION_STATE_BYTES + 1)
    if len(decoded) > MAX_PAGINATION_STATE_BYTES or not decompressor.eof or decompressor.unused_data:
        raise ValueError("Invalid or oversized pagination state")

    checksum, stats = decoded.decode("utf-8").split(";", 1)
    allowed_corpora = set(corpora)
    hits_by_corpus: dict[str, int] = {}
    for pair in stats.split(";") if stats else []:
        corpus, hits = pair.split(":")
        if corpus not in allowed_corpora or corpus in hits_by_corpus or not hits.isascii() or not hits.isdecimal():
            raise ValueError("Invalid pagination hit counts")
        hits_by_corpus[corpus] = int(hits)
    return checksum, hits_by_corpus


async def perform_query(
    concordance_parameters: ConcordanceParameters, ctx: CtxDep, abort_signal: AbortSignal | None = None
) -> AsyncGenerator[handler.ResponseFragment]:
    """Execute a corpus query and stream KWIC results.

    Args:
        concordance_parameters: Parsed and validated concordance parameters.
        ctx: Request-scoped context containing common parameters and services.
        abort_signal: Optional abort handle that can be used to cancel a running query.

    Yields:
        Progress events and dictionaries containing KWIC rows and related metadata.
    """
    stream = ctx.common.stream
    use_cache = ctx.common.cache

    corpora = concordance_parameters.corpora
    cqp_query = concordance_parameters.cqp_query
    within = concordance_parameters.within
    max_hits_per_corpus = concordance_parameters.max_hits_per_corpus
    free_order = concordance_parameters.free_order
    expand_prequeries = concordance_parameters.expand_prequeries
    pagination_state = concordance_parameters.pagination_state
    start = concordance_parameters.start
    end = concordance_parameters.end

    result: dict[str, Any] = {"kwic": []}

    # Checksum for whole query, used to verify pagination_state from the client. The corpora are sorted, as the saved
    # hit counts are per corpus and thus valid for any order of the corpora.
    checksum = utils.get_hash(
        (sorted(corpora), cqp_query, sorted(within.items()), max_hits_per_corpus, expand_prequeries, free_order)
    )

    debug = {}
    if ctx.common.debug:
        debug["checksum"] = checksum

    total_hits = 0
    hits_by_corpus = {}

    # Information about which corpora have how many hits, either from pagination_state or cache
    cached_hits_by_corpus = {}

    # The pagination_state parameter contains previously saved info about corpus hit counts (cached_hits_by_corpus)
    if pagination_state:
        try:
            saved_checksum, saved_hits = _decode_pagination_state(pagination_state, corpora)
        except (ValueError, zlib.error):
            if ctx.common.debug:
                debug["pagination_state_unparseable"] = True
        else:
            if ctx.common.debug:
                debug["pagination_state_read"] = True
            if saved_checksum == checksum:
                cached_hits_by_corpus = saved_hits
            elif ctx.common.debug:
                debug["pagination_state_checksum_mismatch"] = True

    # If we have no usable pagination_state, try to get cached corpus hit counts from memcached instead
    if use_cache and not cached_hits_by_corpus:
        memcached_keys = {}
        cache_prefixes = await caching.cache_prefix(
            ctx.cache, [part for corpus in corpora for part in corpus.split("|")]
        )
        for corpus in corpora:
            corpus_checksum = _concordance_cache_checksum(concordance_parameters, corpus, cache_prefixes)
            memcached_keys[f"{cache_prefixes[corpus.split('|')[0]]}:concordance_size_{corpus_checksum}"] = corpus

        cached_hit_counts = await ctx.cache.get_many(memcached_keys.keys())
        for key in cached_hit_counts:
            cached_hits_by_corpus[memcached_keys[key]] = cached_hit_counts[key]

    start_local = start
    end_local = end

    if cached_hits_by_corpus:
        if ctx.common.debug:
            debug["cache_coverage"] = f"{len(cached_hits_by_corpus)}/{len(corpora)}"
        complete_hits = set(corpora) == set(cached_hits_by_corpus.keys())
    else:
        complete_hits = False

    if abort_signal and abort_signal.is_set():
        return

    if complete_hits:
        # We have cached hit counts available for all corpora, so calculate which corpora need to be queried and
        # then query them in parallel
        corpora_hits = which_hits(corpora, cached_hits_by_corpus, start, end)
        total_hits = sum(cached_hits_by_corpus.values())
        hits_by_corpus = cached_hits_by_corpus
        corpora_kwics = {}
        progress_count = 0

        if len(corpora_hits) > 0:
            progress_total = len(corpora_hits)
            if stream:
                yield handler.ProgressEvent(
                    completed=0,
                    total=progress_total,
                    corpora=list(corpora_hits),
                )

            limiter = CapacityLimiter(settings.PARALLEL_THREADS)
            send, receive = anyio.create_memory_object_stream(0)

            async def _worker(corpus: str, send_channel: anyio.abc.ObjectSendStream) -> None:
                async with send_channel:
                    if abort_signal and abort_signal.is_set():
                        return
                    try:
                        kwic, _ = await anyio.to_thread.run_sync(
                            partial(
                                query_and_parse,
                                concordance_parameters,
                                corpus,
                                start=corpora_hits[corpus][0],
                                end=corpora_hits[corpus][1],
                                cwb=ctx.cwb,
                                mc=ctx.cache.sync,
                                use_cache=use_cache,
                                abort_signal=abort_signal,
                            ),
                            limiter=limiter,
                        )
                    except Exception as e:
                        raise cqp.CQPError(e) from e

                    await send_channel.send((corpus, kwic))

            async with anyio.create_task_group() as tg:
                for corpus in corpora_hits:
                    tg.start_soon(_worker, corpus, send.clone())

                await send.aclose()

                async for corpus, kwic in receive:
                    if abort_signal and abort_signal.is_set():
                        tg.cancel_scope.cancel()
                        return

                    corpora_kwics[corpus] = kwic
                    if stream:
                        progress_count += 1
                        yield handler.ProgressEvent(
                            completed=progress_count,
                            total=progress_total,
                            corpus=corpus,
                            hits=corpora_hits[corpus][1] - corpora_hits[corpus][0] + 1,
                        )

            for corpus in corpora:
                if corpus in corpora_hits:
                    result["kwic"].extend(corpora_kwics[corpus])
    else:
        # cached_hits_by_corpus is missing or incomplete, so we need to query the corpora in
        # serial until we have the needed rows, and then query the remaining corpora
        # in parallel to get number of hits.
        if stream:
            yield handler.ProgressEvent(completed=0, total=len(corpora), corpora=corpora)
        progress_count = 0
        rest_corpora: list[str] = []

        # Serial until we've got all the requested rows
        for i, corpus in enumerate(corpora):
            if abort_signal and abort_signal.is_set():
                return
            if end_local < 0:
                rest_corpora = corpora[i:]
                break
            skip_corpus = False
            nr_hits = 0
            kwic = []
            if corpus in cached_hits_by_corpus:
                nr_hits = cached_hits_by_corpus[corpus]
                if nr_hits - 1 < start_local:
                    kwic = []
                    skip_corpus = True

            if not skip_corpus:
                kwic, nr_hits = await anyio.to_thread.run_sync(
                    partial(
                        query_and_parse,
                        concordance_parameters,
                        corpus,
                        start=start_local,
                        end=end_local,
                        cwb=ctx.cwb,
                        mc=ctx.cache.sync,
                        use_cache=use_cache,
                        abort_signal=abort_signal,
                    )
                )

            hits_by_corpus[corpus] = nr_hits
            total_hits += nr_hits

            # Calculate which hits from next corpus we need, if any
            start_local -= nr_hits
            end_local -= nr_hits
            start_local = max(start_local, 0)

            result["kwic"].extend(kwic)

            if stream:
                progress_count += 1
                yield handler.ProgressEvent(
                    completed=progress_count,
                    total=len(corpora),
                    corpus=corpus,
                    hits=nr_hits,
                )

        if stream:
            yield result
            result = {}

        if rest_corpora:
            if cached_hits_by_corpus:
                for corpus in rest_corpora:
                    if corpus in cached_hits_by_corpus:
                        hits_by_corpus[corpus] = cached_hits_by_corpus[corpus]
                        total_hits += cached_hits_by_corpus[corpus]

            limiter = CapacityLimiter(settings.PARALLEL_THREADS)
            send, receive = anyio.create_memory_object_stream(0)

            async def _worker(corpus: str, send_channel: anyio.abc.ObjectSendStream) -> None:
                async with send_channel:
                    if abort_signal and abort_signal.is_set():
                        return
                    try:
                        _, nr_hits, _ = await anyio.to_thread.run_sync(
                            partial(
                                query_corpus,
                                concordance_parameters,
                                corpus,
                                start=0,
                                end=0,
                                cwb=ctx.cwb,
                                mc=ctx.cache.sync,
                                no_results=True,
                                use_cache=use_cache,
                                abort_signal=abort_signal,
                            ),
                            limiter=limiter,
                        )
                    except Exception as e:
                        raise cqp.CQPError(e) from e

                    await send_channel.send((corpus, nr_hits))

            async with anyio.create_task_group() as tg:
                for corpus in rest_corpora:
                    if corpus not in cached_hits_by_corpus:
                        tg.start_soon(_worker, corpus, send.clone())

                await send.aclose()

                async for corpus, nr_hits in receive:
                    if abort_signal and abort_signal.is_set():
                        tg.cancel_scope.cancel()
                        return
                    hits_by_corpus[corpus] = nr_hits
                    total_hits += nr_hits
                    if stream:
                        progress_count += 1
                        yield handler.ProgressEvent(
                            completed=progress_count,
                            total=len(corpora),
                            corpus=corpus,
                            hits=nr_hits,
                        )

    if ctx.common.debug:
        debug["cqp"] = cqp_query

    # Return hit counts, and save them in pagination_state, in the order of the corpora: otherwise, they would follow
    # the completion order of the parallel queries or the order in the pagination_state of the request. A corpus may
    # lack a count if the client has disconnected, as a parallel worker that starts after that returns without one.
    hits_by_corpus = {corpus: hits_by_corpus[corpus] for corpus in corpora if corpus in hits_by_corpus}

    result["total_hits"] = total_hits
    result["hits_by_corpus"] = hits_by_corpus
    result["corpus_order"] = corpora
    result["pagination_state"] = (
        binascii.b2a_base64(
            zlib.compress(bytes(checksum + ";" + ";".join(f"{c}:{h}" for c, h in hits_by_corpus.items()), "utf-8"))
        )
        .decode("utf-8")
        .replace("+", "-")
        .replace("/", "_")
    )

    if debug:
        result["debug"] = debug

    yield result


async def _perform_sample_query(
    concordance_params: ConcordanceParameters, ctx: CtxDep, abort_signal: AbortSignal | None
) -> AsyncGenerator[handler.ResponseFragment]:
    """Search corpora in random order until a sampled concordance row is found.

    Yields:
        The sampled concordance row, or an empty KWIC result when no match is found.
    """
    corpora = concordance_params.corpora
    random.shuffle(corpora)
    progress_completed = 0
    if ctx.common.stream:
        yield handler.ProgressEvent(completed=0, total=len(corpora), corpora=corpora)

    for corpus in corpora:
        params_corpus = dataclasses.replace(concordance_params, corpora=[corpus])
        corpus_result: dict[str, Any] = {}
        async for item in perform_query(params_corpus, ctx, abort_signal=abort_signal):
            if isinstance(item, handler.ProgressEvent):
                continue
            corpus_result.update(item)

        hits = corpus_result.get("total_hits", 0)
        if ctx.common.stream:
            progress_completed += 1
            yield handler.ProgressEvent(
                completed=progress_completed,
                total=len(corpora),
                corpus=corpus,
                hits=hits,
            )
        if hits > 0:
            corpus_result.pop("total_hits", None)
            corpus_result.pop("hits_by_corpus", None)
            corpus_result.pop("pagination_state", None)
            yield corpus_result
            return

    yield {"kwic": []}


@router.get(
    "/concordance/sample",
    response_model=None,
    responses=handler.docs_response(ConcordanceSampleResponse, corpus_authorization=True, cqp_error=True),
    summary="Sample Concordance",
    description=CONCORDANCE_SAMPLE_DESCRIPTION,
    operation_id="get_concordance_sample",
)
@api_handler
async def concordance_sample_get(
    ctx: QueryCtxDep,
    query: Annotated[ConcordanceSampleQuery, Query()],
    abort_signal: AbortDep = None,
) -> AsyncGenerator[handler.ResponseFragment]:
    """Perform a sample search with the given parameters.

    Returns:
        The sample-search result stream.
    """
    return await _concordance_sample(ctx, query.to_request(ConcordanceSampleRequest), abort_signal)


@router.post(
    "/concordance/sample",
    response_model=None,
    responses=handler.docs_response(ConcordanceSampleResponse, corpus_authorization=True, cqp_error=True),
    summary="Sample Concordance",
    description=CONCORDANCE_SAMPLE_DESCRIPTION,
    operation_id="post_concordance_sample",
)
@api_handler
async def concordance_sample_post(
    ctx: CtxDep,
    request: ConcordanceSampleRequest,
    abort_signal: AbortDep = None,
) -> AsyncGenerator[handler.ResponseFragment]:
    """Perform a sample search with the given parameters.

    Returns:
        The sample-search result stream.
    """
    return await _concordance_sample(ctx, request, abort_signal)


async def _concordance_sample(
    ctx: CtxDep,
    request: ConcordanceSampleRequest,
    abort_signal: AbortSignal | None,
) -> AsyncGenerator[handler.ResponseFragment]:
    """Perform a CQP query and return a random match.

    The query is performed sequentially on the selected corpora in random order until a match is found. No total hit
    count is calculated.

    Returns:
        An async iterator yielding a single KWIC result or an empty KWIC list.
    """
    await auth.check_authorization(request.corpora, ctx)
    request = await query_translation.resolve_search_request(ctx, request)
    assert request.cqp_query is not None
    concordance_params = parse_parameters(
        corpora=request.corpora,
        cqp_query=request.cqp_query,
        offset=0,
        limit=1,
        attributes=request.attributes,
        struct_attributes=request.struct_attributes,
        max_hits_per_corpus=1,
        sort="random",
        random_seed=request.random_seed,
        free_order=request.free_order,
        within=request.within,
        default_within=request.default_within,
        default_context=request.default_context,
        left_context=request.left_context,
        right_context=request.right_context,
        context=request.context,
        expand_prequeries=request.expand_prequeries,
        pagination_state=None,
    )

    return _perform_sample_query(concordance_params, ctx, abort_signal)


@router.get(
    "/concordance",
    response_model=None,
    responses=handler.docs_response(ConcordanceResponse, corpus_authorization=True, cqp_error=True),
    summary="Concordance",
    description=CONCORDANCE_DESCRIPTION,
    operation_id="get_concordance",
)
@api_handler
async def concordance_get(
    ctx: QueryCtxDep,
    query: Annotated[ConcordanceQuery, Query()],
    abort_signal: AbortDep = None,
) -> AsyncGenerator[handler.ResponseFragment]:
    """Perform a concordance search with the given parameters.

    Returns:
        The concordance result stream.
    """
    return await _concordance(ctx, query.to_request(ConcordanceRequest), abort_signal)


@router.post(
    "/concordance",
    response_model=None,
    responses=handler.docs_response(ConcordanceResponse, corpus_authorization=True, cqp_error=True),
    summary="Concordance",
    description=CONCORDANCE_DESCRIPTION,
    operation_id="post_concordance",
)
@api_handler
async def concordance_post(
    ctx: CtxDep,
    request: ConcordanceRequest,
    abort_signal: AbortDep = None,
) -> AsyncGenerator[handler.ResponseFragment]:
    """Perform a concordance search with the given parameters.

    Returns:
        The concordance result stream.
    """
    return await _concordance(ctx, request, abort_signal)


async def _concordance(
    ctx: CtxDep,
    request: ConcordanceRequest,
    abort_signal: AbortSignal | None,
) -> AsyncGenerator[handler.ResponseFragment]:
    """Perform a CQP query and return a number of matches.

    Returns:
        An async iterator yielding KWIC results followed by hit counts and other metadata.
    """
    await auth.check_authorization(request.corpora, ctx)
    request = await query_translation.resolve_search_request(ctx, request)
    assert request.cqp_query is not None
    concordance_params = parse_parameters(
        corpora=request.corpora,
        cqp_query=request.cqp_query,
        offset=request.offset,
        limit=request.limit,
        attributes=request.attributes,
        struct_attributes=request.struct_attributes,
        max_hits_per_corpus=request.max_hits_per_corpus,
        sort=request.sort,
        random_seed=request.random_seed,
        free_order=request.free_order,
        within=request.within,
        default_within=request.default_within,
        default_context=request.default_context,
        left_context=request.left_context,
        right_context=request.right_context,
        context=request.context,
        expand_prequeries=request.expand_prequeries,
        pagination_state=request.pagination_state,
    )

    return perform_query(concordance_params, ctx, abort_signal=abort_signal)


def _concordance_cache_checksum(parameters: ConcordanceParameters, corpus: str, prefixes: dict[str, str]) -> str:
    """Return a checksum for the concordance query parameters and corpus.

    Cache prefixes include cache versions. We need them here for two reasons: saved CQP files do not include the cache
    version, and cached hit counts for aligned queries only include the cache version for the first corpus.

    Returns:
        Checksum shared by saved CQP matches and cached hit counts.
    """
    return utils.get_hash(
        (
            corpus,
            parameters.cqp_query,
            parameters.within[corpus],
            parameters.max_hits_per_corpus,
            parameters.expand_prequeries,
            parameters.free_order,
            tuple(prefixes[part] for part in corpus.split("|")),
        )
    )


def query_corpus(
    concordance_params: ConcordanceParameters,
    corpus: str,
    start: int,
    end: int,
    cwb: CWB,
    mc: MemcachedSyncClient,
    no_results: bool = False,
    use_cache: bool = False,
    abort_signal: AbortSignal | None = None,
) -> tuple[Iterable[str], int, dict[str, dict[str, list[str]]]]:
    """Perform a CQP query on a single corpus and return parsed results.

    Args:
        concordance_params: Parsed and validated concordance parameters.
        corpus: Corpus to query.
        start: Start index of results to return (0-based).
        end: End index of results to return (0-based, inclusive).
        cwb: CWB instance to use for querying.
        no_results: If True, do not return any KWIC rows, only the number of hits.
        use_cache: Whether to use caching for this query.
        mc: Memcached client to use for caching, if use_cache is True.
        abort_signal: Optional abort handle that can be used to cancel a running query.

    Returns:
        A tuple containing:
            - An iterable of KWIC rows (empty if no_results is True).
            - The total number of hits for the query.
            - Available CWB attributes by corpus and attribute type, in CQP output order, or an empty mapping if
              a search attribute is missing or the hit count is cached as zero.

    Raises:
        CQPError: If the CQP query fails.
    """
    cqp_query = concordance_params.cqp_query
    # A new set, as it is edited below for aligned corpora
    attributes = concordance_params.shown_attributes(corpus)
    within = concordance_params.within[corpus]
    context = concordance_params.context[corpus]
    struct_attributes = concordance_params.struct_attributes
    expand_prequeries = concordance_params.expand_prequeries
    free_order = concordance_params.free_order
    max_hits_per_corpus = concordance_params.max_hits_per_corpus
    sort = concordance_params.sort
    random_seed = concordance_params.random_seed

    cache_dir = settings.CACHE_DIR
    cache_max_concordance_cache_size = settings.CACHE_MAX_CONCORDANCE_CACHE_SIZE

    @dataclass
    class ConcordanceCache:
        query: str
        query_temp: str
        filename: Path
        filename_temp: Path
        size_key: str
        is_cached: bool

    cache = None

    if use_cache:
        assert cache_dir is not None

        prefixes = caching.cache_prefix_sync(mc, corpus.split("|"))
        checksum = _concordance_cache_checksum(concordance_params, corpus, prefixes)
        corpus_base = corpus.split("|", 1)[0]
        cache_size_key = f"{prefixes[corpus_base]}:concordance_size_{checksum}"
        cache_hits = mc.get(cache_size_key)
        if cache_hits == 0:
            return (), 0, {}

        unique_id = str(uuid.uuid4())

        cache_query = f"concordance_data_{checksum}"
        cache_query_temp = cache_query + "_" + unique_id

        cache_filename = cache_dir / f"{corpus_base.upper()}:concordance_data_{checksum}"
        cache_filename_temp = cache_filename.with_name(cache_filename.name + "_" + unique_id)

        cache = ConcordanceCache(
            query=cache_query,
            query_temp=cache_query_temp,
            filename=cache_filename,
            filename_temp=cache_filename_temp,
            size_key=cache_size_key,
            is_cached=cache_hits is not None and cache_filename.is_file(),
        )

    # CQP optimization is currently always enabled
    optimize = True

    cqp_params: CQPParams = {"within": within, "cut": max_hits_per_corpus}

    # Handle aligned corpora
    linked_corpus = None
    if "|" in corpus:
        linked = corpus.split("|")
        linked_corpus = linked[1]
        cqp_final = []

        for c in cqp_query:
            cs = c.split("LINKED_CORPUS:")

            # If there are additional queries for the linked corpora, the "within" parameter needs to be applied to the
            # main corpus query only.
            if len(cs) > 1 and within:
                cs[0] = f"{cs[0].rstrip()[:-1]} within {within} : "
                del cqp_params["within"]

            cc = [cs[0]]

            for d in cs[1:]:
                linked_corpora, link_cqp = d.split(None, 1)
                normalized_linked_corpora = {
                    utils.normalize_corpus_id(linked_corpus) for linked_corpus in linked_corpora.split("|")
                }
                if linked[1] in normalized_linked_corpora:
                    cc.append(f"{linked[1].upper()} {link_cqp}")

            cqp_final.append("".join(cc).rstrip(": "))

        cqp_query = cqp_final
        corpus = linked[0]
        attributes.add(utils.normalize_corpus_id(linked[1]))

    # Sorting
    if sort == "left":
        sortcmd = ["sort by word on match[-1] .. match[-3];"]
    elif sort == "keyword":
        sortcmd = ["sort by word;"]
    elif sort == "right":
        sortcmd = ["sort by word on matchend[1] .. matchend[3];"]
    elif sort == "random":
        sortcmd = [f"sort randomize {random_seed or ''};"]
    elif sort:
        # Sort by positional attribute
        sortcmd = [f"sort by {sort};"]
    else:
        sortcmd = []

    # Build the CQP query
    cmd = []

    if cache:
        cmd.append(f'set DataDirectory "{cache_dir}";')

    if linked_corpus:
        cmd.append(f"{linked_corpus.upper()};")
        cmd += cwb.show_attributes()

    cmd.append(f"{corpus.upper()};")

    # This prints the attributes and their relative order:
    cmd += cwb.show_attributes()

    retcode = cqp.QueryOptimizeResult.SUCCESS

    if cache and cache.is_cached:
        # This exact query has been done before. Read corpus positions from cache.
        cmd.append(f"Last = {cache.query};")
        # Touch cache file to delay its removal
        os.utime(cache.filename)
    else:
        for i, c in enumerate(cqp_query):
            cqp_params_temp = cqp_params.copy()
            pre_query = i + 1 < len(cqp_query)

            if pre_query and expand_prequeries:
                cqp_params_temp["expand"] = "to " + cast(str, within)

            if free_order:
                retcode, free_query = cqp.optimize_query(c, cqp_params_temp, free_order=True)
                if retcode == cqp.QueryOptimizeResult.NOT_POSSIBLE:
                    raise cqp.CQPError("Couldn't convert into free-order query.")
                cmd += free_query
            elif optimize and expand_prequeries:
                # We can only optimize when expand_prequeries is enabled
                cmd += cqp.optimize_query(c, cqp_params_temp, find_match=(not pre_query))[1]
            else:
                cmd += cqp.make_query(cqp.make_cqp(c, **cqp_params_temp))

            if pre_query:
                cmd.append("Last;")

    cmd.append("size Last;")

    if cache and not cache.is_cached:
        cmd.append(f"{cache.query_temp} = Last; save {cache.query_temp};")

    if not no_results:
        if free_order and retcode == cqp.QueryOptimizeResult.SUCCESS:
            tokens, _ = cqp.parse_cqp(cqp_query[-1])
            cmd.append("Last;")
            cmd.append(f"cut {start} {end};")
            cmd += cqp.make_query(cqp.make_cqp(f"({' | '.join(set(tokens))})", **cqp_params))

        cmd.append(f"show +{' +'.join(attributes)};")
        if len(context) == 1:
            cmd.append(f"set Context {context[0]};")
        else:
            cmd.append(f"set LeftContext {context[0]};")
            cmd.append(f"set RightContext {context[1]};")
        cmd.append(
            f"set AttributeSeparator '{cqp.ATTRIBUTE_SEPARATOR}'; set TokenSeparator '{cqp.TOKEN_SEPARATOR}'; "
            f"set StructureDelimiter '{cqp.STRUCTURE_DELIMITER}';"
        )
        # The match delimiters are tokens of their own
        cmd.append(
            f"set LeftKWICDelim '{cqp.LEFT_DELIM}{cqp.TOKEN_SEPARATOR}'; "
            f"set RightKWICDelim '{cqp.TOKEN_SEPARATOR}{cqp.RIGHT_DELIM}';"
        )
        if struct_attributes:
            cmd.append(f"set PrintStructures '{', '.join(concordance_params.printed_struct_attributes())}';")
        cmd.append("set ExternalSort yes;")
        cmd += sortcmd
        if free_order and retcode == cqp.QueryOptimizeResult.SUCCESS:
            # The results are already cut to the right range, so print all of them
            cmd.append("cat Last;")
        else:
            cmd.append(f"cat Last {start} {end};")

    cmd.append("exit;")

    # Then we call the CQP binary, and read the results
    lines = cwb.run_cqp(
        cmd, ignore_missing_display_attributes=True, abort_signal=abort_signal, raise_missing_query_attribute=True
    )
    try:
        next(lines)  # Skip the CQP version
    except cqp.MissingQueryAttributeError:
        if cache and not cache.is_cached:
            # A failed search can leave a previous result in Last, which CQP can still print and save.
            cache.filename_temp.unlink(missing_ok=True)
            mc.add(cache.size_key, 0)
        return (), 0, {}

    # Remove cache file if it exceeds max cache file size
    if cache and not cache.is_cached and cache_max_concordance_cache_size:
        assert cache_dir is not None
        cache_file = cache.filename_temp
        try:
            if cache_file.is_file() and cache_file.stat().st_size > cache_max_concordance_cache_size:
                cache_file.unlink()
        except FileNotFoundError:
            pass

    # Read the attributes and their relative order
    attrs = {}
    if linked_corpus:
        attrs[linked_corpus] = cwb.read_attributes(lines)
    attrs[corpus] = cwb.read_attributes(lines)

    # Read the size of the query, i.e., the number of results
    nr_hits = int(next(lines))

    if cache and not cache.is_cached:
        # Save number of hits
        mc.add(cache.size_key, nr_hits)

        if nr_hits:
            try:
                cache.filename_temp.rename(cache.filename)
            except FileNotFoundError:
                pass
        else:
            # Remove the cache file if the query returned no hits.
            cache.filename_temp.unlink(missing_ok=True)

    return lines, nr_hits, attrs


def _parse_line_header(line: str) -> tuple[str | None, int | None, str]:
    """Parse the header portion of a concordance line.

    Args:
        line: Raw concordance line from CWB.

    Returns:
        A tuple of (`aligned_corpus`, `position`, `remaining_line`). The remaining line is without the space after the
        header. If this is an aligned corpus result, `aligned_corpus` is set and `position` is `None`. Otherwise,
        `aligned_corpus` is `None` and `position` contains the match position.
    """
    header, remainder = line.split(":", 1)
    remainder = remainder.removeprefix(" ")
    if header.startswith("-->"):
        # For aligned corpora, every other line is the aligned result
        return utils.normalize_corpus_id(header[3:]), None, remainder
    # This is the result row for the query corpus
    return None, int(header), remainder


def _split_line(line: str) -> tuple[str, list[str], dict[str, int]]:
    """Split a concordance line of the query corpus into its `PrintStructures` prefix and its words.

    The line has the `PrintStructures` prefix (an empty string if none) and the words of the left context, the match
    and the right context, all separated by `cqp.TOKEN_SEPARATOR`. The match is delimited by `cqp.LEFT_DELIM` and
    `cqp.RIGHT_DELIM`, each of them a word of its own.

    Args:
        line: The line after the header.

    Returns:
        A tuple of the prefix (an empty string if none), the words without the match delimiters, and the match with
        its `start` and `end` (exclusive) word indices.

    Raises:
        ValueError: If the line does not have both match delimiters.
    """
    # CQP adds a token separator before the first word even without a prefix, as the line already contains the match
    # position then (`add_sep_to_line_if_not_empty` in cqp/concordance.c). The prefix cannot contain a token separator,
    # so the first one ends it.
    prefix, *words = line.split(cqp.TOKEN_SEPARATOR)
    try:
        start = words.index(cqp.LEFT_DELIM)
        end = words.index(cqp.RIGHT_DELIM, start)
    except ValueError:
        raise ValueError("No match delimiters") from None
    del words[end], words[start]
    return prefix, words, {"start": start, "end": end - 1}


def _parse_line_structs(prefix: str, struct_attrs: list[str]) -> dict[str, str | None]:
    """Parse the values of the structural attributes in the `PrintStructures` prefix of a concordance line.

    The prefix has `<name value>` for each attribute printed, in the order of `struct_attrs`, followed by `: `. CQP
    leaves out the attributes without values, and it prints `<name>` for an attribute whose structure does not contain
    the match. A value can contain `><`: only if it is followed by the name of an attribute that comes later in
    `struct_attrs` and a space or `>`, the value is cut there.

    Args:
        prefix: The prefix, or an empty string if the line has none.
        struct_attrs: The structural attributes for `PrintStructures` that are in the corpus, in its order.

    Returns:
        The value of each attribute printed by its name, `None` for an attribute printed without a value.

    Raises:
        ValueError: If the prefix does not have the attributes in `struct_attrs` in their order.
    """
    if not prefix:
        return {}
    if not (prefix.startswith("<") and prefix.endswith(">: ")):
        raise ValueError(f"Invalid PrintStructures prefix {prefix!r}")
    names_pattern = "|".join(re.escape(name) for name in struct_attrs)
    linestructs: dict[str, str | None] = {}
    last_index = -1
    # Without the `<` at the start and `>: ` at the end, so the tags are separated by `><`
    for part in re.split(rf"><(?=(?:{names_pattern})(?:[ >]|$))", prefix[1:-3]):
        name, has_value, value = part.partition(" ")
        index = struct_attrs.index(name) if name in struct_attrs else -1
        if index > last_index:
            linestructs[name] = value if has_value else None
            last_index = index
            continue
        # An attribute that is not after the previous one is part of the value of the previous one
        previous_value = linestructs[struct_attrs[last_index]] if last_index >= 0 else None
        if previous_value is None:
            raise ValueError(f"Invalid PrintStructures prefix {prefix!r}")
        linestructs[struct_attrs[last_index]] = previous_value + "><" + part
    return linestructs


def _split_word(word: str) -> tuple[list[str], str, list[str]]:
    """Split a word of a concordance line into its opening structure tags, its values and its closing structure tags.

    Each tag is enclosed in `cqp.STRUCTURE_DELIMITER`, so splitting the word on it gives the tags at the odd indices.
    The values of the positional attributes are at the even index between the opening and closing tags, and the other
    even indices have empty strings.

    Args:
        word: The word, with the tags and values of a token.

    Returns:
        A tuple of the opening tags, such as `<sentence_id s1>`, the values of the positional attributes, and the
        closing tags, such as `</sentence_id>`.

    Raises:
        ValueError: If the structure delimiters do not enclose the tags before and after the values.
    """
    # Most words have no tags
    if cqp.STRUCTURE_DELIMITER not in word:
        return [], word, []
    parts = word.split(cqp.STRUCTURE_DELIMITER)
    tags = parts[1::2]
    opening_tags = list(itertools.takewhile(lambda tag: not tag.startswith("</"), tags))
    closing_tags = tags[len(opening_tags) :]
    values_index = 2 * len(opening_tags)
    if (
        len(parts) % 2 == 0
        or any(parts[:values_index:2])
        or any(parts[values_index + 2 :: 2])
        or not all(tag.startswith("</") for tag in closing_tags)
    ):
        raise ValueError(f"Invalid structure tags in {word!r}")
    return opening_tags, parts[values_index], closing_tags


@dataclass(frozen=True, slots=True)
class _LimitBoundaries:
    """The structures of the context limits starting and ending at a token, by their structural attribute names."""

    starts: frozenset[str] = frozenset()
    ends: frozenset[str] = frozenset()


_NO_LIMIT_BOUNDARIES = _LimitBoundaries()


def _parse_tokens(
    words: list[str],
    p_attrs: list[str],
    s_attrs: set[str],
    limit_s_attrs: set[str],
) -> tuple[list[dict], list[_LimitBoundaries]]:
    """Parse tokens from concordance line words.

    Each word has the values of the positional attributes, separated by `cqp.ATTRIBUTE_SEPARATOR`, and the structure
    tags, enclosed in `cqp.STRUCTURE_DELIMITER` (see `_split_word`). The tags of the structural attributes in neither
    `s_attrs` nor `limit_s_attrs` are ignored.

    The boundaries of the structural attributes of the context limits are returned separately under their exact names,
    because the tokens give the end of an attribute whose name contains an underscore, and the start of one with values,
    under the part before the underscore: `</line_group>` closes `line`, and `<sentence_id s1>` opens `sentence`.

    A word that cannot be parsed raises `ValueError`, which `query_parse_lines` catches. That is the case if:
    - its structure tags are invalid;
    - it has a different number of positional attribute values than `p_attrs`;
    - a structural attribute with values whose name contains no underscore, such as `line` in `<line 1>`, is in
      `s_attrs`.

    Args:
        words: List of words from the concordance line.
        p_attrs: List of positional CWB attributes to extract.
        s_attrs: Set of structural CWB attributes to recognize and include in the tokens.
        limit_s_attrs: Set of structural CWB attributes of the context limits to recognize and return as limit
            boundaries. They are included in the tokens only if they are also in `s_attrs`.

    Returns:
        A tuple of the tokens and the context limit boundaries at each token.
    """
    tokens: list[dict] = []
    limit_boundaries: list[_LimitBoundaries] = []

    for word in words:
        opening_tags, values, closing_tags = _split_word(word)
        structs: dict = {}
        limit_starts: set[str] = set()
        limit_ends: set[str] = set()

        for tag in opening_tags:
            struct, has_value, struct_value = tag[1:-1].partition(" ")
            if struct in limit_s_attrs:
                limit_starts.add(struct)
            if struct not in s_attrs:
                continue
            if has_value:
                # A structural attribute with a value (`<s_n 123>`)
                struct_tag, struct_attr = struct.split("_", 1)
                structs.setdefault("open", {}).setdefault(struct_tag, {})[struct_attr] = struct_value
            else:
                # A structural attribute without a value (`<s>`)
                structs.setdefault("open", {}).setdefault(struct, {})

        # From the right, so that the closing tags keep their order in the word, and of the tags with the same part
        # before the underscore, the last one is kept
        for tag in reversed(closing_tags):
            closing_struct = tag[2:-1]
            if closing_struct in limit_s_attrs:
                limit_ends.add(closing_struct)
            if closing_struct not in s_attrs:
                continue
            structs.setdefault("close", [])
            closing_tag = closing_struct.split("_")[0]
            if closing_tag not in structs["close"]:
                structs["close"].insert(0, closing_tag)

        positional_attributes = {
            attr: cqp.translate_undef(val)
            for (attr, val) in zip(p_attrs, values.split(cqp.ATTRIBUTE_SEPARATOR), strict=True)
        }
        token: dict[str, str | dict | None] = {
            "word": positional_attributes.pop("word"),
            "attributes": positional_attributes,
        }
        if structs:
            # Convert dict into list
            if "open" in structs:
                structs["open"] = [{k: v} for k, v in structs["open"].items()]
            token["structs"] = structs
        tokens.append(token)
        if limit_starts or limit_ends:
            limit_boundaries.append(_LimitBoundaries(frozenset(limit_starts), frozenset(limit_ends)))
        else:
            limit_boundaries.append(_NO_LIMIT_BOUNDARIES)

    return tokens, limit_boundaries


# The context in words on each side of a match outside all structures of a structural context, as in CQP
_NO_STRUCTURE_CONTEXT = 20


def _is_outside_structures(boundaries: list[_LimitBoundaries], position: int, struct: str) -> bool:
    """Return whether the token at `position` is outside all spans of structure `struct`, as far as the row shows.

    The token is outside if the nearest boundary of `struct` on its left is the end of a span or, if there is none on
    the left, the nearest one on its right is the start of a span. If the row has no boundary of `struct` on either
    side, the token is taken to be inside.

    Args:
        boundaries: The context limit boundaries at each token of the row.
        position: The index of the token in the row.
        struct: The structural attribute name of the structure, as in `ContextLimit.unit`.

    Returns:
        Whether the token is outside all spans of `struct`.
    """
    for index in range(position, -1, -1):
        if index < position and struct in boundaries[index].ends:
            return True
        if struct in boundaries[index].starts:
            return False
    # The left scan has handled a span starting at position
    for index in range(position, len(boundaries)):
        if struct in boundaries[index].starts:
            return True
        if struct in boundaries[index].ends:
            return False
    return False


def _context_limit_start(boundaries: list[_LimitBoundaries], match: dict[str, int], limit: ContextLimit) -> int:
    """Return the index of the first token within `limit` on the left of `match`.

    If the first token of the match is outside all structures of the limit (see `_is_outside_structures`), the context
    is `_NO_STRUCTURE_CONTEXT` words, as in CQP. If the row has too few structures of the limit on the left, the result
    is the start of the row.

    Args:
        boundaries: The context limit boundaries at each token of the row.
        match: The match of the row, with `start` and `end` (exclusive) token indices.
        limit: The limit for the left context.

    Returns:
        The index of the first token of the trimmed row.
    """
    match_start = match["start"]
    if limit.unit == "words":
        return max(0, match_start - limit.count)
    if _is_outside_structures(boundaries, match_start, limit.unit):
        return max(0, match_start - _NO_STRUCTURE_CONTEXT)
    # The start of the structure containing the first match token is the first one found
    found = 0
    for index in range(match_start, -1, -1):
        if limit.unit in boundaries[index].starts:
            found += 1
            if found == limit.count:
                return index
    return 0


def _context_limit_end(boundaries: list[_LimitBoundaries], match: dict[str, int], limit: ContextLimit) -> int:
    """Return the index after the last token within `limit` on the right of `match`.

    If the last token of the match is outside all structures of the limit (see `_is_outside_structures`), the context
    is `_NO_STRUCTURE_CONTEXT` words, as in CQP. If the row has too few structures of the limit on the right, the
    result is the end of the row.

    Args:
        boundaries: The context limit boundaries at each token of the row.
        match: The match of the row, with `start` and `end` (exclusive) token indices.
        limit: The limit for the right context.

    Returns:
        The index after the last token of the trimmed row.
    """
    match_end = match["end"]
    if limit.unit == "words":
        return min(len(boundaries), match_end + limit.count)
    if _is_outside_structures(boundaries, match_end - 1, limit.unit):
        return min(len(boundaries), match_end + _NO_STRUCTURE_CONTEXT)
    # The end of the structure containing the last match token is the first one found
    found = 0
    for index in range(match_end - 1, len(boundaries)):
        if limit.unit in boundaries[index].ends:
            found += 1
            if found == limit.count:
                return index + 1
    return len(boundaries)


def _apply_context_limits(
    tokens: list[dict],
    boundaries: list[_LimitBoundaries],
    match: dict[str, int],
    left_limits: ContextLimits,
    right_limits: ContextLimits,
) -> tuple[list[dict], dict[str, int]]:
    """Trim the context of a KWIC row to the context limits.

    The context is trimmed to the tightest of the limits on each side. A structural limit with no boundaries in the
    row has no effect.

    Args:
        tokens: The tokens of the row.
        boundaries: The context limit boundaries at each token of the row, as returned by `_parse_tokens`.
        match: The match of the row, with `start` and `end` (exclusive) indices in `tokens`.
        left_limits: The limits for the left context.
        right_limits: The limits for the right context.

    Returns:
        A tuple of the trimmed tokens and the match with its indices adjusted to them.
    """
    start = max((_context_limit_start(boundaries, match, limit) for limit in left_limits), default=0)
    end = min((_context_limit_end(boundaries, match, limit) for limit in right_limits), default=len(tokens))
    return tokens[start:end], {**match, "start": match["start"] - start, "end": match["end"] - start}


def _remove_positional_attributes(tokens: list[dict], attributes: set[str]) -> None:
    """Remove the positional attributes `attributes` from `tokens` in place.

    This removes the values of a positional attribute that CQP shows because a context limit uses it as its unit.

    Args:
        tokens: The tokens of a row, edited in place.
        attributes: The names of the positional attributes to remove.
    """
    if not attributes:
        return
    for token in tokens:
        for attribute in attributes:
            token["attributes"].pop(attribute, None)


def query_parse_lines(
    concordance_params: ConcordanceParameters,
    corpus: str,
    lines: Iterable[str],
    attrs: dict[str, dict[str, list[str]]],
    abort_signal: AbortSignal | None = None,
) -> list[dict]:
    """Parse concordance lines from CWB.

    Trim the context of each row to the context limits of `corpus`, and leave out the attributes that `query_corpus`
    shows only for the limits. The rows of an aligned corpus are not trimmed.

    Skip these lines:
    - the lines that cannot be parsed, logging a single warning of them;
    - the aligned lines of a skipped row;
    - the lines of an aligned corpus not paired with the base corpus in `corpus`, which CQP prints for an alignment
      attribute among the shown attributes.

    Args:
        concordance_params: Parsed concordance parameters.
        corpus: Name of the corpus being queried.
        lines: Iterable of raw concordance lines from CWB.
        attrs: Available CWB attributes of the corpora in `corpus` by corpus and attribute type, in CQP output order.
        abort_signal: Optional signal to abort processing.

    Returns:
        List of KWIC row dictionaries.
    """
    attributes = concordance_params.attributes
    free_order = concordance_params.free_order
    base_corpus = corpus.split("|", 1)[0]

    # Only limits in words or in structures of the corpus have an effect
    left_limits, right_limits = (
        tuple(limit for limit in limits if limit.unit == "words" or limit.unit in attrs[base_corpus]["s"])
        for limits in concordance_params.context_limits[corpus]
    )

    # query_corpus also shows the units of the context limits. Their structural attributes are parsed only as limit
    # boundaries unless requested, and their positional attributes are removed from the tokens unless requested.
    limit_units = concordance_params.context_limit_units(corpus)
    shown_attributes = concordance_params.shown_attributes(corpus)

    # Filter the shown positional and the requested structural attributes to those that are actually available in the
    # (base) corpus.
    active_p_attrs = shown_attributes.intersection(attrs[base_corpus]["p"])
    active_s_attrs = attributes.intersection(attrs[base_corpus]["s"])
    hidden_p_attrs = active_p_attrs - attributes
    # For aligned corpora, we can only use the attributes that are present in both corpora.
    p_attrs = {name: [attr for attr in available["p"] if attr in active_p_attrs] for name, available in attrs.items()}
    s_attrs = {name: active_s_attrs.intersection(available["s"]) for name, available in attrs.items()}
    limit_s_attrs = {name: limit_units.intersection(available["s"]) for name, available in attrs.items()}
    # The structural attributes for `PrintStructures` in its order, as CQP prints them
    ls_attrs = [attr for attr in concordance_params.printed_struct_attributes() if attr in attrs[base_corpus]["s"]]

    last_line_span: tuple[int, int] | tuple[()] = ()
    kwic: list[dict] = []
    # Whether to skip the aligned lines that follow, because their row was skipped
    skip_aligned = True
    # The position of the match of the current row
    row_position = None
    # The lines that cannot be parsed are logged once after the loop, as there may be many of them
    nr_skipped_lines = 0
    first_skipped_line: tuple[str, int | None, ValueError] | None = None

    for raw_line in lines:
        if abort_signal and abort_signal.is_set():
            return []

        # Parse header to get aligned corpus info and position
        aligned, position, line = _parse_line_header(raw_line)
        if aligned:
            # Skip the lines of an aligned corpus not paired with the base corpus in `corpus` (as in `BASE|ALIGNED`):
            # `attrs` has no attributes for it, and it may not be authorized. CQP prints such lines when the corpus is
            # in the shown attributes, as a requested attribute or as the unit of a context limit.
            if aligned not in attrs:
                continue
            # The aligned lines follow the line of their row
            if skip_aligned or line == "(no alignment found)":
                continue
        else:
            # Skip the aligned lines of this row unless the row is added below
            skip_aligned = True
            row_position = position

        line_corpus = aligned or base_corpus
        try:
            if aligned:
                # An aligned line has no `PrintStructures` prefix or match, and CQP adds no token separator before its
                # first word
                linestructs, words, match = {}, line.split(cqp.TOKEN_SEPARATOR), {}
            else:
                prefix, words, match = _split_line(line)
                linestructs = _parse_line_structs(prefix, ls_attrs)
            tokens, limit_boundaries = _parse_tokens(
                words, p_attrs[line_corpus], s_attrs[line_corpus], limit_s_attrs[line_corpus]
            )
        except ValueError as error:
            nr_skipped_lines += 1
            if first_skipped_line is None:
                first_skipped_line = (line_corpus, row_position, error)
            continue

        # Handle aligned corpus results, whose context is not limited
        if aligned:
            _remove_positional_attributes(tokens, hidden_p_attrs)
            kwic[-1].setdefault("aligned", {})[aligned] = tokens
            continue

        match["position"] = cast(int, position)

        # Trim before the free-order deduplication below, which compares the spans of the trimmed rows
        if left_limits or right_limits:
            tokens, match = _apply_context_limits(tokens, limit_boundaries, match, left_limits, right_limits)
        _remove_positional_attributes(tokens, hidden_p_attrs)

        # Build KWIC row
        kwic_row: dict[str, Any] = {
            "corpus": corpus,
            "matches": [match],
        }
        if linestructs:
            kwic_row["structs"] = linestructs
        kwic_row["tokens"] = tokens

        # Handle free-order query deduplication
        if free_order:
            line_span = (match["position"] - match["start"], match["position"] - match["start"] + len(tokens) - 1)
            if line_span == last_line_span:
                kwic[-1]["matches"].append(match)
            else:
                kwic.append(kwic_row)
            last_line_span = line_span
        else:
            kwic.append(kwic_row)
        skip_aligned = False

    if first_skipped_line:
        # The lines cannot be parsed if the corpus contains the separator characters of the CQP output, if a requested
        # structural attribute with values has no underscore in its name (such as `line` in `<line 1>`), or because of a
        # bug. The error message is truncated, as it may contain a long part of the line, with corpus content.
        logger.warning(
            "Skipped %d concordance lines of %s that cannot be parsed, the first of %s at position %s: %.200s",
            nr_skipped_lines,
            corpus,
            *first_skipped_line,
        )
    return kwic


def query_and_parse(
    concordance_params: ConcordanceParameters,
    corpus: str,
    start: int,
    end: int,
    cwb: CWB,
    mc: MemcachedSyncClient,
    no_results: bool = False,
    use_cache: bool = False,
    abort_signal: AbortSignal | None = None,
) -> tuple[list[dict], int]:
    """Perform a CQP query on a single corpus and return parsed results.

    If rows are requested and the corpus has hits from `start` on but lacks the unit of the context for CQP, query it
    again with a context that it has (see `ConcordanceParameters.with_available_context`). With caching, the second
    query reads the hits from the cache. As the context comes from the request, this is logged only at the INFO level.

    Args:
        concordance_params: Parsed and validated concordance parameters.
        corpus: Corpus to query.
        start: Start index of results to return.
        end: End index of results to return.
        cwb: CWB instance to use for querying.
        mc: Memcached client to use for caching, if use_cache is True.
        no_results: If True, do not return any KWIC rows, only the number of hits.
        use_cache: Whether to use caching for this query.
        abort_signal: Optional abort handle that can be used to cancel a running query.

    Returns:
        A tuple containing:
            - A list of KWIC rows (empty if no_results is True).
            - The total number of hits for the query.
    """
    query = partial(
        query_corpus,
        corpus=corpus,
        start=start,
        end=end,
        cwb=cwb,
        mc=mc,
        no_results=no_results,
        use_cache=use_cache,
        abort_signal=abort_signal,
    )
    lines, nr_hits, attrs = query(concordance_params)
    # Only the rows have context, and CQP printed rows only if requested and if there are hits from `start` on
    if start < nr_hits and not no_results:
        base_corpus = corpus.split("|", 1)[0]
        available_params = concordance_params.with_available_context(corpus, attrs[base_corpus])
        if available_params is not None:
            logger.info(
                "Corpus %s lacks a context unit of %r for CQP, so using %r instead",
                corpus,
                concordance_params.context[corpus],
                available_params.context[corpus],
            )
            concordance_params = available_params
            lines, nr_hits, attrs = query(concordance_params)
    kwic = query_parse_lines(concordance_params, corpus, lines, attrs, abort_signal=abort_signal) if nr_hits else []
    return kwic, nr_hits


def which_hits(corpora: list, stats: dict, start: int, end: int) -> dict[str, tuple[int, int]]:
    """Given total hit counts for each corpus, determine which corpora contain hits in the requested range.

    Args:
        corpora: List of corpus names.
        stats: Dict mapping corpus names to total hit counts.
        start: Global start index.
        end: Global end index.

    Returns:
        Dict mapping corpus names to (start, end) hit ranges within that corpus.
    """
    corpus_ranges = {}
    for corpus in corpora:
        hits = stats[corpus]
        if hits > start:
            corpus_ranges[corpus] = (start, min(hits - 1, end))

        start -= hits
        end -= hits
        start = max(start, 0)
        if end < 0:
            break

    return corpus_ranges
