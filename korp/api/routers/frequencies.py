"""Routes for calculating word and annotation frequencies in corpora."""

import dataclasses
import itertools
import re
from collections import Counter, defaultdict
from collections.abc import AsyncGenerator, AsyncIterator, Collection, Iterable
from dataclasses import dataclass, field
from datetime import date, datetime
from functools import partial
from typing import TYPE_CHECKING, Annotated, Any, Literal, TypeAlias, cast

import anyio
from anyio import CapacityLimiter
from dateutil.relativedelta import relativedelta
from fastapi import APIRouter, Query
from pydantic import BeforeValidator, Field, StringConstraints
from pydantic.json_schema import SkipJsonSchema

from korp import auth, caching, cqp, handler, query_translation, utils
from korp.api import params, schemas
from korp.api.requests import QueryRequestModel, RequestModel
from korp.config import settings
from korp.cqp import CQPParams
from korp.dependencies import AbortDep, AbortSignal, CtxDep, QueryCtxDep
from korp.handler import APIValidationError, api_handler
from korp.memcached import CacheError, MemcachedSyncClient

from . import info, token_distribution

if TYPE_CHECKING:
    import anyio.abc

RELATIVE_MULTIPLIER = 1_000_000  # For relative frequencies per million tokens
DATEFROM = "text_datefrom"
TIMEFROM = "text_timefrom"
DATETO = "text_dateto"
TIMETO = "text_timeto"


router = APIRouter(tags=["Statistics"])

FREQUENCIES_DESCRIPTION = """Calculate frequencies for one or more CWB attributes (annotations) in the result of a
CQP query.

The response contains absolute counts and relative frequencies. Relative frequencies are expressed as hits per one
million tokens.

Use `group_by` for positional CWB attributes (token annotations) and `group_by_struct` for structural CWB
attributes (usually sentence or document annotations). If neither is supplied, the route groups by `word`. To count
the value of a specific token in a multi-token query, mark that token as the CQP target with `@`, for example
`[pos = "JJ"] @[pos = "NN"]`.

Repeat the `cqp` parameter to run prequeries in sequence. Repeat the `subcqp` parameter to add subqueries over the final
main-query result. `results` contains the main query first, followed by subquery results with a `cqp` field. Each result
contains `rows` grouped by the specified attributes, with `combined` frequencies and sparse per-corpus `corpora`
frequencies. Rows are sorted by combined absolute frequency descending, then grouped value, before applying `offset` and
`limit`. The result's `combined` and `corpora` metadata contain full unsliced sums and distinct-value counts
(`total_rows`). `include_combined` and `include_per_corpus` control those fields in both rows and metadata.

When `stream=true`, this route emits `progress` events. Each event reports the number of completed and total work items,
along with the corpus whose processing just finished. With `relative_to_struct`, each corpus is queried twice, doubling
the total work items.
"""

CORPUS_FREQUENCIES_DESCRIPTION = """Calculate frequencies for all tokens in the selected corpora, grouped by the
requested CWB attributes (annotations).

This is the optimized variant to use when no CQP query is needed, for example when listing all part-of-speech values or
all word forms in a corpus. It uses the same grouping and formatting parameters as `/frequencies`, except it does not
accept `cqp` or `subcqp`.

If neither `group_by` nor `group_by_struct` is supplied, the route groups by `word`. The `result` object contains `rows`
grouped by the specified attributes and full unsliced `combined` and `corpora` metadata. Rows are sorted by combined
absolute frequency descending, then grouped value, before pagination. Per-corpus row entries are sparse: a missing
corpus means zero hits for that value. `include_combined` and `include_per_corpus` control those fields in both rows and
metadata.
"""

FREQUENCIES_TIME_DESCRIPTION = f"""Calculate the frequency of a query over time.

The response contains absolute counts and relative frequencies per time period. Relative frequencies are expressed as
hits per one million tokens for the corresponding time period.

Each statistics item contains period records with inclusive ISO 8601 `start` and `end` boundaries. Yearly, monthly, and
daily periods use dates; hourly, minute, and second periods use date-times. A value of `null` means there is no corpus
data for that period; `0` means data exists but the query had no hits. Undated material is represented by a record with
`dated: false` and no boundaries. Adjacent granularity units with identical values are combined into one period.

### Time Matching Strategies

{params.TIME_STRATEGY_DESCRIPTION}

Repeat the `subcqp` parameter to add subqueries over the final main-query result. `combined` and each entry in `corpora`
are always arrays: the first item is the main query result and the following items are the subquery results, each with a
`cqp` field.

When `stream=true`, this route emits `progress` events. Each event reports the number of completed and total work items,
along with the corpus whose processing just finished.
"""

GroupByParam: TypeAlias = Annotated[
    list[params.Attribute] | SkipJsonSchema[None],
    Query(
        description=(
            "Positional CWB attributes (token annotations) to group results by. "
            "Defaults to `word` if neither `group_by` nor `group_by_struct` is supplied."
        ),
        examples=[["word"], ["pos", "lemma"]],
    ),
    BeforeValidator(utils.split_csv),
]

GroupByStructParam: TypeAlias = Annotated[
    list[params.Attribute] | SkipJsonSchema[None],
    Query(
        description=(
            "Structural CWB attributes (usually sentence or document annotations) to group "
            "results by. The value at the first token of the match is used."
        ),
        examples=[["text_author"], ["text_author", "text_title"]],
    ),
    BeforeValidator(utils.split_csv),
]

OffsetParam: TypeAlias = Annotated[
    int,
    Query(
        description=(
            "Number of result rows to skip after sorting by absolute frequency (descending), then grouped value."
        ),
        ge=0,
        examples=[0],
    ),
]

LimitParam: TypeAlias = Annotated[
    int,
    Query(
        description="Maximum number of result rows to return after `offset`. Use `0` for no limit.",
        ge=0,
        examples=[25],
    ),
]

IgnoreCaseParam: TypeAlias = Annotated[
    list[params.Attribute] | SkipJsonSchema[None],
    Query(
        description="CWB attributes whose values should be lowercased before counting.",
        examples=[["word"], ["word", "lemma"]],
    ),
    BeforeValidator(utils.split_csv),
]

SubCQPParam: TypeAlias = Annotated[
    list[str] | SkipJsonSchema[None],
    Query(
        description=(
            "CQP subqueries to perform over the final main-query result. Repeat the `subcqp` parameter to provide "
            "multiple subqueries."
        ),
        json_schema_extra={"explode": True},
        examples=[['[lex contains "tsunami..nn.1"]', '[lex contains "flodvåg..nn.1"]']],
    ),
]

RelativeToStructParam: TypeAlias = Annotated[
    list[params.Attribute] | SkipJsonSchema[None],
    Query(
        description=(
            "Structural CWB attributes to use as the denominator for relative frequencies instead of total corpus "
            "size. "
            "Every value must also be included in `group_by_struct`."
        ),
        examples=[["text_author"]],
    ),
    BeforeValidator(utils.split_csv),
]

StripSuffixParam: TypeAlias = Annotated[
    list[params.Attribute] | SkipJsonSchema[None],
    Query(
        description=(
            "CWB attributes whose annotation suffixes should be stripped before grouping. "
            "The server's `STRIP_SUFFIX_PATTERN` determines which suffixes are recognized; by default, "
            "integer pointers and decimal scores are removed, including both in a combined value."
        ),
        examples=[["sense"]],
    ),
    BeforeValidator(utils.split_csv),
]

MaxValuesPerSetParam: TypeAlias = Annotated[
    list[Annotated[str, StringConstraints(pattern=rf"^{utils.CQP_IDENTIFIER_PATTERN}(?::\d+)?$")]]
    | SkipJsonSchema[None],
    Query(
        description=(
            "CWB attributes for which only the first N values in a set should be counted. "
            "Use `attr:n`; if `:n` is omitted, N defaults to 1. Usually used together with `split`."
        ),
        examples=[["sense:3"], ["sense:3", "lemma"]],
    ),
    BeforeValidator(utils.split_csv),
]


class FrequencyCounts(schemas.ResponseModel):
    """Absolute and relative frequencies for a grouped value or result sum."""

    absolute: int = Field(..., description="Absolute frequency.", examples=[598])
    relative: float = Field(..., description="Relative frequency per one million tokens.", examples=[13.765536])


class FrequencyRow(schemas.ResponseModel):
    """A grouped frequency row."""

    value: dict[str, list[str | None]] = Field(
        ...,
        description=(
            "Grouped CWB attribute values. Every value is an array: positional values contain one value per token in "
            "the match, while structural values normally contain one value."
        ),
        examples=[{"word": ["run"], "pos": ["VB"]}, {"text_author": ["Söderberg, Hjalmar"]}],
    )
    combined: FrequencyCounts | SkipJsonSchema[None] = Field(
        None, description="Combined frequencies. Omitted when `include_combined=false`."
    )
    corpora: dict[str, FrequencyCounts] | SkipJsonSchema[None] = Field(
        None,
        description=(
            "Frequencies per corpus. Corpora with zero hits for this value are omitted. "
            "Omitted when `include_per_corpus=false`."
        ),
    )


class FrequencyMetadata(schemas.ResponseModel):
    """Summary of a full result before pagination."""

    sums: FrequencyCounts = Field(..., description="Frequency sums over the full unsliced result.")
    total_rows: int = Field(..., description="Number of distinct grouped values before pagination.", examples=[241])


class FrequencyStatistics(schemas.ResponseModel):
    """Statistics grouped by value for one query or subquery."""

    rows: list[FrequencyRow] = Field(
        ..., description="Grouped values sorted by combined absolute frequency descending, then grouped value."
    )
    combined: FrequencyMetadata | SkipJsonSchema[None] = Field(
        None, description="Combined result metadata. Omitted when `include_combined=false`."
    )
    corpora: dict[str, FrequencyMetadata] | SkipJsonSchema[None] = Field(
        None, description="Metadata for every selected corpus. Omitted when `include_per_corpus=false`."
    )
    cqp: str | SkipJsonSchema[None] = Field(None, description="Subquery CQP string. Included only for subqueries.")


class FrequenciesResponse(schemas.CommonResponse):
    """Response model for `/frequencies`."""

    results: list[FrequencyStatistics] = Field(
        ..., description="Main-query statistics followed by subquery statistics, each with its CQP string."
    )


class CorpusFrequenciesResponse(schemas.CommonResponse):
    """Response model for `/frequencies/corpus`."""

    result: FrequencyStatistics = Field(..., description="Complete-corpus frequency statistics.")


PeriodBoundary: TypeAlias = date | datetime


class FrequencyTimePeriod(schemas.ResponseModel):
    """Absolute and relative frequencies for a dated period."""

    start: PeriodBoundary = Field(..., description="Inclusive ISO 8601 start boundary.", examples=["2010-01-01"])
    end: PeriodBoundary = Field(..., description="Inclusive ISO 8601 end boundary.", examples=["2011-12-31"])
    absolute: int | None = Field(
        ..., description="Absolute frequency, or null when the period has no corpus data.", examples=[354]
    )
    relative: float | None = Field(
        ...,
        description="Relative frequency per one million tokens, or null when there is no corpus data.",
        examples=[65.265],
    )


class UndatedFrequencyTimePeriod(schemas.ResponseModel):
    """Absolute and relative frequencies for undated material."""

    dated: Literal[False] = Field(..., description="Always false for undated material.")
    absolute: int | None = Field(..., description="Absolute frequency for undated material.")
    relative: float | None = Field(..., description="Relative frequency per one million undated tokens.")


FrequencyTimePeriodRecord: TypeAlias = FrequencyTimePeriod | UndatedFrequencyTimePeriod


class TimeStatistics(schemas.ResponseModel):
    """Time-series statistics for one query or subquery."""

    periods: list[FrequencyTimePeriodRecord] = Field(
        ...,
        description=(
            "Periods containing absolute and relative frequencies. A value of `null` means there is no "
            "corpus data for that period; `0` means data exists but the query had no hits."
        ),
        examples=[
            [
                {
                    "start": "2017-01-01",
                    "end": "2017-12-31",
                    "absolute": 354,
                    "relative": 65.265,
                }
            ]
        ],
    )
    sums: FrequencyCounts = Field(..., description="Frequency sums over the time series.")
    cqp: str | SkipJsonSchema[None] = Field(
        None, description="Subquery CQP string. Included only for `subcqp` results."
    )


class FrequenciesTimeResponse(schemas.CommonResponse):
    """Response model for `/frequencies/time` route."""

    corpora: dict[str, list[TimeStatistics]] | SkipJsonSchema[None] = Field(
        None,
        description=(
            "Time-series statistics per corpus, always as arrays. Omitted when `include_per_corpus=false`. The main "
            "query is "
            "first, followed by `subcqp` results."
        ),
    )
    combined: list[TimeStatistics] | SkipJsonSchema[None] = Field(
        None,
        description=(
            "Combined time-series statistics for all corpora, always as an array with the main query first. Omitted "
            "when `include_combined=false`."
        ),
    )


@dataclass
class FrequencyParameters:
    """Parameters for a frequency query, parsed and validated."""

    corpora: list[str]
    cqp_query: list[str | list[str]]
    subcqp: list[str] = dataclasses.field(default_factory=list)
    group_by: list[tuple[str, bool]] = dataclasses.field(default_factory=list)
    within: dict[str, str | None] = dataclasses.field(default_factory=lambda: defaultdict(lambda: None))
    ignore_case: set[str] = dataclasses.field(default_factory=set)
    simple: bool = False
    relative_to_struct: list[tuple[str, bool]] = dataclasses.field(default_factory=list)
    split: set[str] = dataclasses.field(default_factory=set)
    strip_suffix: set[str] = dataclasses.field(default_factory=set)
    max_values_per_set: dict[str, int] = dataclasses.field(default_factory=dict)
    expand_prequeries: bool = True
    start: int = 0
    end: int = -1
    cut: int | None = None


def parse_frequency_parameters(
    corpora: list[str],
    cqp_query: list[str] | None,
    subcqp: list[str] | None,
    group_by: list[str] | None,
    group_by_struct: list[str] | None,
    within: list[str] | None,
    default_within: str | None,
    cut: int | None,
    ignore_case: list[str] | None,
    relative_to_struct: list[str] | None,
    split: list[str] | None,
    strip_suffix: list[str] | None,
    max_values_per_set: list[str] | None,
    simple: bool,
    expand_prequeries: bool,
    offset: int,
    limit: int | None,
) -> FrequencyParameters:
    """Parse and validate frequency query parameters.

    Returns:
        A FrequencyParameters instance with parsed parameters.

    Raises:
        APIValidationError: If any parameter is invalid.
    """
    group_by = sorted(set(group_by)) if group_by else []
    group_by_struct = sorted(set(group_by_struct)) if group_by_struct else []

    if not group_by and not group_by_struct:
        group_by = ["word"]

    group_by_combined = [(g, False) for g in group_by] + [(g, True) for g in group_by_struct]

    ignore_case_set = set(ignore_case) if ignore_case else set()

    try:
        within_dict = cqp.parse_within(within, default_within)
    except ValueError as exc:
        raise APIValidationError(str(exc)) from exc

    relative_to_structs = sorted(set(relative_to_struct)) if relative_to_struct else []
    if not all(r in group_by_struct for r in relative_to_structs):
        raise APIValidationError("All 'relative_to_struct' values also need to be present in 'group_by_struct'.")

    relative_to = [(r, True) for r in relative_to_structs]

    max_values = {}
    if max_values_per_set:
        for t in max_values_per_set:
            if ":" in t:
                try:
                    max_values[t.split(":")[0]] = int(t.split(":")[1])
                except ValueError as exc:
                    raise APIValidationError(f"Malformed value for 'max_values_per_set': {t!r}.") from exc
            else:
                max_values[t] = 1

    subcqp = subcqp or []
    cqp_combined: list[str | list[str]] = []
    if cqp_query:
        cqp_combined.extend(cqp_query)

    if len(cqp_combined) > 1 and expand_prequeries and not all(within_dict[c] for c in corpora):
        raise APIValidationError("Multiple CQP queries requires 'within' or 'expand_prequeries=false'")

    if subcqp:
        cqp_combined.append(subcqp)

    if cqp_combined == ["[]"]:
        simple = True

    return FrequencyParameters(
        corpora=corpora,
        cqp_query=cqp_combined,
        subcqp=subcqp,
        group_by=group_by_combined,
        within=within_dict,
        ignore_case=ignore_case_set,
        simple=simple,
        relative_to_struct=relative_to,
        split=set(split) if split else set(),
        strip_suffix=set(strip_suffix) if strip_suffix else set(),
        max_values_per_set=max_values,
        expand_prequeries=expand_prequeries,
        start=offset,
        end=-1 if limit is None or limit == 0 else offset + limit - 1,
        cut=cut,
    )


def _strip_suffix(tok: str) -> str:
    """Strip recognized annotation suffixes from a token.

    Args:
        tok: Token string, possibly with suffixes like "word:123:1.350".

    Returns:
        Token with all recognized suffixes removed.
    """
    pattern = re.compile(settings.STRIP_SUFFIX_PATTERN)
    while match := pattern.search(tok):
        if match.end() != len(tok) or match.start() == match.end():
            break
        tok = tok[: match.start()]
    return tok


def _parse_ngram_groups(
    ngram_groups: list[str],
    group_by: list[tuple[str, bool]],
    split: set[str],
    strip_suffix: set[str],
    max_values_per_set: dict[str, int],
) -> list[tuple[tuple[str, ...], ...]]:
    """Parse ngram groups into expanded ngram tuples.

    Args:
        ngram_groups: Raw ngram group strings from count output.
        group_by: List of (attribute, is_struct) tuples.
        split: Attributes to split on.
        strip_suffix: Attributes to strip recognized suffixes from.
        max_values_per_set: Dict of attribute to maximum values per set.

    Returns:
        List of ngram tuple collections, one per group.
    """
    all_ngrams = []

    for i, ngram in enumerate(ngram_groups):
        strip_suffixes = group_by[i][0] in strip_suffix

        # Split value sets and treat each value as a hit
        if group_by[i][0] in split:
            tokens = [t + "|" for t in ngram.split("| ")]  # We can't split on just space due to spaces in annotations
            tokens[-1] = tokens[-1][:-1]
            if group_by[i][0] in max_values_per_set:
                split_tokens = [
                    [x for x in token.split("|") if x][: max_values_per_set[group_by[i][0]]]
                    if token not in {"", "|"}
                    else [""]
                    for token in tokens
                ]
            else:
                split_tokens = [
                    [x for x in token.split("|") if x] if token not in {"", "|"} else [""] for token in tokens
                ]

            # Strip recognized suffixes from each value in the set.
            if strip_suffixes:
                for j in range(len(split_tokens)):
                    split_tokens[j] = [_strip_suffix(t) for t in split_tokens[j]]

            ngrams = tuple(itertools.product(*split_tokens))
        else:
            ngrams = (tuple(ngram.split(" ")),) if not group_by[i][1] else ((ngram,),)
            if strip_suffixes:
                ngrams = tuple(tuple(_strip_suffix(value) for value in values) for values in ngrams)

        all_ngrams.append(ngrams)

    return all_ngrams


Ngram: TypeAlias = tuple[tuple[str, ...], ...]


@dataclass
class _FrequencyRowCounts:
    """Counts for one grouped value across all corpora."""

    combined: FrequencyCounts = field(default_factory=lambda: FrequencyCounts(absolute=0, relative=0.0))
    corpora: dict[str, FrequencyCounts] = field(default_factory=dict)


_FrequencyAccumulator: TypeAlias = dict[Ngram, _FrequencyRowCounts]


def _accumulate_ngram_stats(
    cross: Iterable[Ngram],
    freq: int,
    statistics: _FrequencyAccumulator,
    corpus_size: int,
    relative_to_struct: list[tuple[str, bool]],
    relative_to_pos: list[int],
    relative_to_freqs: dict | None,
    corpus: str,
) -> None:
    """Accumulate corpus and combined counts under each grouped value."""
    for ngram in cross:
        if ngram not in statistics:
            statistics[ngram] = _FrequencyRowCounts()
        row = statistics[ngram]
        if corpus not in row.corpora:
            row.corpora[corpus] = FrequencyCounts(absolute=0, relative=0.0)
        counts = row.corpora[corpus]
        counts.absolute += freq
        row.combined.absolute += freq

        if relative_to_struct and relative_to_freqs:
            # Structural denominators use the first token of each selected attribute.
            denominator_key = tuple(ngram[pos][0:1] for pos in relative_to_pos)
            counts.relative += freq / relative_to_freqs["corpora"][corpus][denominator_key] * RELATIVE_MULTIPLIER
            row.combined.relative += freq / relative_to_freqs["combined"][denominator_key] * RELATIVE_MULTIPLIER
        else:
            counts.relative += freq / corpus_size * RELATIVE_MULTIPLIER


def _grouped_value(ngram: Ngram, group_by: list[tuple[str, bool]]) -> dict[str, list[str | None]]:
    """Serialize positional and structural grouped values as token arrays.

    Returns:
        Attribute names mapped to token values, with undefined positional values represented as null.
    """
    return {
        name: list(values) if is_struct else [cqp.translate_undef(value) for value in values]
        for (name, is_struct), values in zip(group_by, ngram, strict=True)
    }


def _finalize_frequency_results(
    statistics: _FrequencyAccumulator,
    corpora: list[str],
    group_by: list[tuple[str, bool]],
    relative_to_struct: list[tuple[str, bool]],
    total_size: int,
    start: int,
    end: int,
    *,
    include_combined: bool = True,
    include_per_corpus: bool = True,
    subcqp: str | None = None,
) -> FrequencyStatistics:
    """Summarize all values and return a page sorted by combined count and grouped value.

    Returns:
        Sorted value rows with full unsliced metadata for the requested scopes.
    """
    corpus_metadata = {
        corpus: FrequencyMetadata(sums=FrequencyCounts(absolute=0, relative=0.0), total_rows=0) for corpus in corpora
    }
    absolute_sum = 0
    for row in statistics.values():
        absolute_sum += row.combined.absolute
        if not relative_to_struct:
            row.combined.relative = row.combined.absolute / total_size * RELATIVE_MULTIPLIER if total_size else 0.0
        for corpus, counts in row.corpora.items():
            metadata = corpus_metadata[corpus]
            metadata.total_rows += 1
            metadata.sums.absolute += counts.absolute
            metadata.sums.relative += counts.relative

    sorted_rows = sorted(statistics.items(), key=lambda item: (-item[1].combined.absolute, item[0]))
    page = sorted_rows[start : None if end == -1 else end + 1]
    return FrequencyStatistics(
        rows=[
            FrequencyRow(
                value=_grouped_value(ngram, group_by),
                combined=row.combined if include_combined else None,
                corpora=row.corpora if include_per_corpus else None,
            )
            for ngram, row in page
        ],
        combined=FrequencyMetadata(
            sums=FrequencyCounts(
                absolute=absolute_sum,
                relative=absolute_sum / total_size * RELATIVE_MULTIPLIER if total_size else 0.0,
            ),
            total_rows=len(statistics),
        )
        if include_combined
        else None,
        corpora=corpus_metadata if include_per_corpus else None,
        cqp=subcqp,
    )


async def perform_frequency_query(
    frequency_params: FrequencyParameters,
    ctx: CtxDep,
    abort_signal: AbortSignal | None,
    *,
    include_combined: bool = True,
    include_per_corpus: bool = True,
) -> AsyncGenerator[handler.ResponseFragment]:
    """Perform the frequency query based on the given parameters.

    This is a helper function called by route handlers.

    Args:
        frequency_params: Parsed frequency query parameters.
        ctx: The request context.
        abort_signal: Event to signal abortion of the query.
        include_combined: Whether to include combined statistics in the public result.
        include_per_corpus: Whether to include per-corpus statistics in the public result.

    Yields:
        Progress events and frequency-result dictionaries.

    Raises:
        ValueError: If there is an error parsing the results.
    """
    stream = ctx.common.stream
    corpora = frequency_params.corpora
    cqp_combined = frequency_params.cqp_query
    subcqp = frequency_params.subcqp
    group_by = frequency_params.group_by
    within = frequency_params.within
    ignore_case = frequency_params.ignore_case
    simple = frequency_params.simple
    relative_to_struct = frequency_params.relative_to_struct
    split = frequency_params.split
    strip_suffix = frequency_params.strip_suffix
    max_values_per_set = frequency_params.max_values_per_set
    expand_prequeries = frequency_params.expand_prequeries
    start = frequency_params.start
    end = frequency_params.end

    result: dict[str, Any] = {}
    debug = {}
    zero_hits: set[str] = set()
    read_from_cache = 0
    total_size = 0

    if ctx.common.cache:
        # Use cache to skip corpora with zero hits
        memcached_keys = {}
        cache_prefixes = await caching.cache_prefix(ctx.cache, corpora)
        for c in corpora:
            corpus_checksum = utils.get_hash(
                (cqp_combined, group_by, within[c], sorted(ignore_case), expand_prequeries)
            )
            memcached_keys[f"{cache_prefixes[c]}:count_size_{corpus_checksum}"] = c

        cached_size = await ctx.cache.get_many(memcached_keys.keys())
        for key in cached_size:
            nr_hits = cached_size[key][0]
            read_from_cache += 1
            if nr_hits == 0:
                zero_hits.add(memcached_keys[key])
                total_size += cached_size[key][1]

        if ctx.common.debug:
            debug["cache_coverage"] = f"{read_from_cache}/{len(corpora)}"

    statistics = [_FrequencyAccumulator() for _ in range(len(subcqp) + 1)]

    progress_completed = 0
    processing_corpora = [c for c in corpora if c not in zero_hits]
    progress_total = len(processing_corpora)

    # If relative_to_struct is specified, we need to run a separate query to get the counts for each structural value.
    relative_to_freqs = {}
    if relative_to_struct:
        relative_parameters = FrequencyParameters(
            cqp_query=["[]"],
            corpora=corpora,
            group_by=relative_to_struct,  # Group by struct
            split=split,
            simple=True,
        )

        relative_to_result = {}
        async for fragment in perform_frequency_query(relative_parameters, ctx, abort_signal):
            if isinstance(fragment, handler.ProgressEvent):
                progress_total = fragment.total + len(processing_corpora)
                progress_completed = fragment.completed
                yield handler.ProgressEvent(
                    completed=progress_completed,
                    total=progress_total,
                    corpus=fragment.corpus,
                    corpora=corpora if fragment.corpora is not None else None,
                )
            else:
                relative_to_result.update(fragment)

        if abort_signal and abort_signal.is_set():
            return

        relative_to_freqs = {"combined": {}, "corpora": defaultdict(dict)}

        for row in relative_to_result["results"][0]["rows"]:
            key = tuple(tuple(values) for _, values in sorted(row["value"].items()))
            relative_to_freqs["combined"][key] = row["combined"]["absolute"]
            for corpus, counts in row["corpora"].items():
                relative_to_freqs["corpora"][corpus][key] = counts["absolute"]

    frequency_worker = frequency_query_worker if not simple else simple_frequency_query_worker

    if stream and not relative_to_struct:
        # Initial yield to indicate which corpora will be processed
        yield handler.ProgressEvent(completed=0, total=progress_total, corpora=processing_corpora)

    if abort_signal and abort_signal.is_set():
        return

    # Calculate which positions in group_by correspond to relative_to_struct for later use in workers
    relative_to_pos = [i for i, g in enumerate(group_by) if relative_to_struct and g in relative_to_struct]

    limiter = CapacityLimiter(settings.PARALLEL_THREADS)
    send, receive = anyio.create_memory_object_stream(0)

    async def _worker(corpus: str, send_channel: anyio.abc.ObjectSendStream) -> None:
        """Worker function to run a frequency query in a thread.

        Args:
            corpus: The corpus to query.
            send_channel: The channel to send results back.

        Raises:
            CQPError: If the CQP query fails.
        """
        async with send_channel:  # Closes the channel when done
            if abort_signal and abort_signal.is_set():
                return
            try:
                lines, nr_hits, corpus_size = await anyio.to_thread.run_sync(
                    partial(  # Use partial to be able to pass keyword arguments
                        frequency_worker,
                        ctx=ctx,
                        corpus=corpus,
                        cqp_query=cqp_combined,
                        group_by=group_by,
                        within=within[corpus],
                        ignore_case=ignore_case,
                        expand_prequeries=expand_prequeries,
                        use_cache=ctx.common.cache,
                        cache_max=settings.CACHE_MAX_STATS,
                        abort_signal=abort_signal,
                    ),
                    limiter=limiter,
                )
            except Exception as e:
                raise cqp.CQPError(str(e)) from e

            await send_channel.send((corpus, lines, nr_hits, corpus_size))

    async with anyio.create_task_group() as tg:
        for c in corpora:
            if c not in zero_hits:
                tg.start_soon(_worker, c, send.clone())

        await send.aclose()  # Close the original send channel

        async for c, lines, _nr_hits, corpus_size in receive:
            if abort_signal and abort_signal.is_set():
                tg.cancel_scope.cancel()
                return

            total_size += corpus_size
            query_no = 0
            for line in lines:
                if line == cqp.END_OF_LINE:
                    # EOL means the start of a new subcqp result
                    query_no += 1
                    continue
                freq, ngram = line.lstrip().split(" ", 1)

                ngram_groups = ngram.split("\t") if len(group_by) > 1 else [ngram]

                # Sanity check: ngram_groups must match expected number of group_by columns
                if len(ngram_groups) != len(group_by):
                    raise ValueError(
                        f"Error parsing result for corpus '{c}'. This is most likely due to a structural "
                        "attribute containing tabs, which is not supported."
                    )

                all_ngrams = _parse_ngram_groups(ngram_groups, group_by, split, strip_suffix, max_values_per_set)
                cross = itertools.product(*all_ngrams)

                _accumulate_ngram_stats(
                    cross=cross,
                    freq=int(freq),
                    statistics=statistics[query_no],
                    corpus_size=corpus_size,
                    relative_to_struct=relative_to_struct,
                    relative_to_pos=relative_to_pos,
                    relative_to_freqs=relative_to_freqs if relative_to_struct else None,
                    corpus=c,
                )

            if stream:
                progress_completed += 1
                yield handler.ProgressEvent(
                    completed=progress_completed,
                    total=progress_total,
                    corpus=c,
                )

    if abort_signal and abort_signal.is_set():
        return

    result["results"] = [
        _finalize_frequency_results(
            statistics=query_statistics,
            corpora=corpora,
            group_by=group_by,
            relative_to_struct=relative_to_struct,
            total_size=total_size,
            start=start,
            end=end,
            include_combined=include_combined,
            include_per_corpus=include_per_corpus,
            subcqp=subcqp[query_no - 1] if query_no else None,
        ).model_dump(exclude_none=True)
        for query_no, query_statistics in enumerate(statistics)
    ]

    if ctx.common.debug:
        debug.update({"cqp": cqp_combined, "simple": simple})
        result["debug"] = debug

    yield result


class FrequenciesRequest(query_translation.SearchQueryRequest):
    """Request for query frequency statistics."""

    json_array_fields = frozenset(
        {
            "corpora",
            "cqp_query",
            "query",
            "query_language",
            "subcqp",
            "group_by",
            "group_by_struct",
            "within",
            "ignore_case",
            "relative_to_struct",
            "split",
            "strip_suffix",
            "max_values_per_set",
        }
    )
    json_array_fields_allowing_commas = frozenset({"cqp_query", "query", "query_language", "subcqp"})

    corpora: params.CorporaParam
    subcqp: SubCQPParam = None
    group_by: GroupByParam = None
    group_by_struct: GroupByStructParam = None
    within: params.WithinParam = None
    default_within: params.DefaultWithinParam = None
    offset: OffsetParam = 0
    limit: LimitParam = 25
    ignore_case: IgnoreCaseParam = None
    relative_to_struct: RelativeToStructParam = None
    split: params.SplitParam = None
    strip_suffix: StripSuffixParam = None
    max_values_per_set: MaxValuesPerSetParam = None
    expand_prequeries: params.ExpandPrequeriesParam = True
    include_combined: params.IncludeCombinedParam = True
    include_per_corpus: params.IncludePerCorpusParam = True


class CorpusFrequenciesRequest(RequestModel):
    """Request for complete corpus frequency statistics."""

    json_array_fields = FrequenciesRequest.json_array_fields - {"cqp_query", "query", "query_language", "subcqp"}

    corpora: params.CorporaParam
    group_by: GroupByParam = None
    group_by_struct: GroupByStructParam = None
    within: params.WithinParam = None
    default_within: params.DefaultWithinParam = None
    offset: OffsetParam = 0
    limit: LimitParam = 25
    ignore_case: IgnoreCaseParam = None
    relative_to_struct: RelativeToStructParam = None
    split: params.SplitParam = None
    strip_suffix: StripSuffixParam = None
    max_values_per_set: MaxValuesPerSetParam = None
    expand_prequeries: params.ExpandPrequeriesParam = True
    include_combined: params.IncludeCombinedParam = True
    include_per_corpus: params.IncludePerCorpusParam = True


class FrequenciesQuery(QueryRequestModel, FrequenciesRequest):
    """GET query for query frequency statistics."""

    csv_fields = FrequenciesRequest.json_array_fields - FrequenciesRequest.json_array_fields_allowing_commas


class CorpusFrequenciesQuery(QueryRequestModel, CorpusFrequenciesRequest):
    """GET query for complete corpus frequency statistics."""

    csv_fields = CorpusFrequenciesRequest.json_array_fields


@router.get(
    "/frequencies",
    response_model=None,
    responses=handler.docs_response(FrequenciesResponse, corpus_authorization=True, cqp_error=True),
    summary="Statistics",
    description=FREQUENCIES_DESCRIPTION,
    operation_id="get_frequencies",
)
@api_handler
async def frequencies_get(
    ctx: QueryCtxDep,
    query: Annotated[FrequenciesQuery, Query()],
    abort_signal: AbortDep = None,
) -> AsyncIterator[handler.ResponseFragment]:
    """Calculate frequency statistics for a CQP query.

    Returns:
        The frequency result stream.
    """
    return await _frequencies(ctx, query.to_request(FrequenciesRequest), abort_signal)


@router.post(
    "/frequencies",
    response_model=None,
    responses=handler.docs_response(FrequenciesResponse, corpus_authorization=True, cqp_error=True),
    summary="Statistics",
    description=FREQUENCIES_DESCRIPTION,
    operation_id="post_frequencies",
)
@api_handler
async def frequencies_post(
    ctx: CtxDep, request: FrequenciesRequest, abort_signal: AbortDep = None
) -> AsyncIterator[handler.ResponseFragment]:
    """Calculate frequency statistics for a CQP query.

    Returns:
        The frequency result stream.
    """
    return await _frequencies(ctx, request, abort_signal)


async def _frequencies(
    ctx: CtxDep, request: FrequenciesRequest, abort_signal: AbortSignal | None
) -> AsyncIterator[handler.ResponseFragment]:
    """Perform a CQP query and return a count of the given words/CWB attributes.

    Returns:
        An async iterator yielding count result dictionaries.

    Raises:
        APIValidationError: When both `include_per_corpus` and `include_combined` are false.
    """
    if not request.include_per_corpus and not request.include_combined:
        raise APIValidationError("At least one of `include_per_corpus` and `include_combined` must be true.")

    await auth.check_authorization(request.corpora, ctx)
    request = await query_translation.resolve_search_request(ctx, request)
    assert request.cqp_query is not None
    frequency_params = parse_frequency_parameters(
        corpora=request.corpora,
        cqp_query=request.cqp_query,
        subcqp=request.subcqp,
        group_by=request.group_by,
        group_by_struct=request.group_by_struct,
        within=request.within,
        default_within=request.default_within,
        cut=None,
        ignore_case=request.ignore_case,
        relative_to_struct=request.relative_to_struct,
        split=request.split,
        strip_suffix=request.strip_suffix,
        max_values_per_set=request.max_values_per_set,
        simple=False,
        expand_prequeries=request.expand_prequeries,
        offset=request.offset,
        limit=request.limit,
    )

    return perform_frequency_query(
        frequency_params,
        ctx,
        abort_signal,
        include_combined=request.include_combined,
        include_per_corpus=request.include_per_corpus,
    )


@router.get(
    "/frequencies/corpus",
    response_model=None,
    responses=handler.docs_response(CorpusFrequenciesResponse, corpus_authorization=True, cqp_error=True),
    summary="Complete Statistics",
    description=CORPUS_FREQUENCIES_DESCRIPTION,
    operation_id="get_corpus_frequencies",
)
@api_handler
async def corpus_frequencies_get(
    ctx: QueryCtxDep,
    query: Annotated[CorpusFrequenciesQuery, Query()],
    abort_signal: AbortDep = None,
) -> AsyncIterator[handler.ResponseFragment]:
    """Calculate corpus frequency statistics for all tokens, grouped by the given CWB attributes.

    Returns:
        The corpus-frequency result stream.
    """
    return await _corpus_frequencies(ctx, query.to_request(CorpusFrequenciesRequest), abort_signal)


@router.post(
    "/frequencies/corpus",
    response_model=None,
    responses=handler.docs_response(CorpusFrequenciesResponse, corpus_authorization=True, cqp_error=True),
    summary="Complete Statistics",
    description=CORPUS_FREQUENCIES_DESCRIPTION,
    operation_id="post_corpus_frequencies",
)
@api_handler
async def corpus_frequencies_post(
    ctx: CtxDep, request: CorpusFrequenciesRequest, abort_signal: AbortDep = None
) -> AsyncIterator[handler.ResponseFragment]:
    """Calculate corpus frequency statistics for all tokens, grouped by the given CWB attributes.

    Returns:
        The corpus-frequency result stream.
    """
    return await _corpus_frequencies(ctx, request, abort_signal)


async def _corpus_frequencies(
    ctx: CtxDep, request: CorpusFrequenciesRequest, abort_signal: AbortSignal | None
) -> AsyncIterator[handler.ResponseFragment]:
    """Like `/frequencies` but for every single value of the given CWB attributes.

    Returns:
        An async iterator yielding count result dictionaries.

    Raises:
        APIValidationError: When both `include_per_corpus` and `include_combined` are false.
    """
    if not request.include_per_corpus and not request.include_combined:
        raise APIValidationError("At least one of `include_per_corpus` and `include_combined` must be true.")

    await auth.check_authorization(request.corpora, ctx)
    frequency_params = parse_frequency_parameters(
        corpora=request.corpora,
        cqp_query=["[]"],
        subcqp=None,
        group_by=request.group_by,
        group_by_struct=request.group_by_struct,
        within=request.within,
        default_within=request.default_within,
        cut=None,
        ignore_case=request.ignore_case,
        relative_to_struct=request.relative_to_struct,
        split=request.split,
        strip_suffix=request.strip_suffix,
        max_values_per_set=request.max_values_per_set,
        simple=True,
        expand_prequeries=request.expand_prequeries,
        offset=request.offset,
        limit=request.limit,
    )

    return _perform_corpus_frequency_query(
        frequency_params,
        ctx,
        abort_signal,
        include_combined=request.include_combined,
        include_per_corpus=request.include_per_corpus,
    )


async def _perform_corpus_frequency_query(
    frequency_params: FrequencyParameters,
    ctx: CtxDep,
    abort_signal: AbortSignal | None,
    *,
    include_combined: bool = True,
    include_per_corpus: bool = True,
) -> AsyncGenerator[handler.ResponseFragment]:
    """Yield progress events and complete-corpus statistics in a single `result` object."""
    async for fragment in perform_frequency_query(
        frequency_params,
        ctx,
        abort_signal,
        include_combined=include_combined,
        include_per_corpus=include_per_corpus,
    ):
        if isinstance(fragment, dict):
            fragment["result"] = fragment.pop("results")[0]
        yield fragment


class FrequenciesTimeRequest(query_translation.SearchQueryRequest):
    """Request for query frequencies over time."""

    json_array_fields = frozenset({"corpora", "cqp_query", "query", "query_language", "subcqp", "within"})
    json_array_fields_allowing_commas = frozenset({"cqp_query", "query", "query_language", "subcqp"})

    corpora: params.CorporaParam
    subcqp: SubCQPParam = None
    within: params.WithinParam = None
    default_within: params.DefaultWithinParam = None
    expand_prequeries: params.ExpandPrequeriesParam = True
    granularity: params.GranularityParam = params.Granularity.year
    date_from: params.DateFromParam = None
    date_to: params.DateToParam = None
    strategy: params.StrategyParam = params.TimeStrategy.some_overlaps
    include_combined: params.IncludeCombinedParam = True
    include_per_corpus: params.IncludePerCorpusParam = True


class FrequenciesTimeQuery(QueryRequestModel, FrequenciesTimeRequest):
    """GET query for query frequencies over time."""

    csv_fields = FrequenciesTimeRequest.json_array_fields - FrequenciesTimeRequest.json_array_fields_allowing_commas


@dataclass(frozen=True, slots=True)
class _FrequencyTimeRequestState:
    """Validated and prepared state shared by the frequency-time route and its stream."""

    frequency_params: FrequencyParameters
    corpus_data: dict
    date_range: token_distribution.ValidatedDateRange
    effective_date_from: datetime | None
    effective_date_to: datetime | None


def _parse_corpus_date(value: str) -> datetime:
    """Parse a corpus date string into a datetime object, handling 1-4 digit years.

    Returns:
        The parsed corpus date and time.
    """
    value = re.sub(r"^([0-9]{1,3})(?=-)", lambda match: match[1].zfill(4), value)
    return utils.strptime(re.sub(r"\D", "", value))


async def _resolve_frequencies_time_request(
    ctx: CtxDep,
    corpora: params.CorporaParam,
    cqp_query: params.CQPParam,
    subcqp: SubCQPParam = None,
    within: params.WithinParam = None,
    default_within: params.DefaultWithinParam = None,
    expand_prequeries: params.ExpandPrequeriesParam = True,
    granularity: params.GranularityParam = params.Granularity.year,
    date_from: params.DateFromParam = None,
    date_to: params.DateToParam = None,
    include_per_corpus: params.IncludePerCorpusParam = True,
    include_combined: params.IncludeCombinedParam = True,
) -> _FrequencyTimeRequestState:
    """Prepare and validate frequency-time parameters before the streaming response is created.

    Returns:
        The parsed frequency parameters and corpus metadata needed by the stream.

    Raises:
        APIValidationError: If a parameter rule is violated.
    """
    frequency_params = parse_frequency_parameters(
        corpora=corpora,
        cqp_query=cqp_query,
        subcqp=subcqp,
        group_by=None,
        group_by_struct=None,
        within=within,
        default_within=default_within,
        cut=None,
        ignore_case=None,
        relative_to_struct=None,
        split=None,
        strip_suffix=None,
        max_values_per_set=None,
        simple=True,
        expand_prequeries=expand_prequeries,
        offset=0,
        limit=None,
    )

    if not include_per_corpus and not include_combined:
        raise APIValidationError("At least one of `include_per_corpus` and `include_combined` must be true.")

    date_range = token_distribution.validate_date_range(date_from, date_to)
    parsed_date_from = date_range.parsed_date_from
    parsed_date_to = date_range.parsed_date_to

    corpus_data = await info.get_corpus_info(ctx=ctx, corpora=frequency_params.corpora, no_combined_cache=True)
    if parsed_date_from is None or parsed_date_to is None:
        for corpus in corpus_data["corpora"].values():
            first_date = corpus["info"].get("first_date")
            last_date = corpus["info"].get("last_date")
            if first_date and last_date:
                first_date = _parse_corpus_date(first_date)
                last_date = _parse_corpus_date(last_date)
                parsed_date_from = min(parsed_date_from, first_date) if parsed_date_from else first_date
                parsed_date_to = max(parsed_date_to, last_date) if parsed_date_to else last_date

    max_points = 3600
    granularity_units = {
        params.Granularity.year: "years",
        params.Granularity.month: "months",
        params.Granularity.day: "days",
        params.Granularity.hour: "hours",
        params.Granularity.minute: "minutes",
        params.Granularity.second: "seconds",
    }
    add = relativedelta(**{granularity_units[granularity]: max_points})  # type: ignore
    if parsed_date_from and parsed_date_to and parsed_date_to > parsed_date_from + add:
        raise APIValidationError(
            f"The date range is too large (over {max_points} points) for the selected granularity. Use 'date_from' and "
            "'date_to' to limit the range."
        )
    return _FrequencyTimeRequestState(
        frequency_params=frequency_params,
        corpus_data=corpus_data,
        date_range=date_range,
        effective_date_from=parsed_date_from,
        effective_date_to=parsed_date_to,
    )


@dataclass(frozen=True, slots=True)
class _FrequencyPeriodData:
    """Internal absolute and relative frequencies for one period."""

    start: int | None
    end: int | None
    absolute: int | None
    relative: float | None


def _serialize_frequency_period(period: _FrequencyPeriodData, granularity: params.Granularity) -> dict[str, Any]:
    """Serialize one internal frequency period for the public response.

    Returns:
        A dated or undated public frequency-period record.
    """
    values = {"absolute": period.absolute, "relative": period.relative}
    if period.start is None or period.end is None:
        return {"dated": False, **values}
    return {**token_distribution.serialize_period_bounds(period.start, period.end, granularity), **values}


def _containing_token_period(
    periods: Iterable[token_distribution.TokenPeriodData],
    start: int | None,
) -> token_distribution.TokenPeriodData | None:
    """Find the token period containing a dated or undated boundary.

    Returns:
        The containing token period, if any.
    """
    for period in periods:
        if start is None:
            if not period.dated:
                return period
        elif period.start is not None and period.end is not None and period.start <= start <= period.end:
            return period
    return None


def _frequency_periods(
    corpus_periods: list[token_distribution.TokenPeriodData],
    search_periods: list[token_distribution.TokenPeriodData],
    granularity: params.Granularity,
) -> list[_FrequencyPeriodData]:
    """Overlay query counts on corpus periods and retain their boundaries.

    Returns:
        Non-overlapping frequency periods covering all corpus periods.
    """
    result: list[_FrequencyPeriodData] = []
    dated_search = [period for period in search_periods if period.dated]
    undated_search = next((period for period in search_periods if not period.dated), None)

    def append(period: token_distribution.TokenPeriodData, absolute: int | None) -> None:
        relative = (
            absolute / period.tokens * RELATIVE_MULTIPLIER if absolute is not None and period.tokens > 0 else None
        )
        result.append(
            _FrequencyPeriodData(
                start=period.start,
                end=period.end,
                absolute=absolute,
                relative=relative,
            )
        )

    for corpus_period in corpus_periods:
        if not corpus_period.dated:
            absolute = undated_search.tokens if undated_search else 0
            append(corpus_period, absolute if corpus_period.tokens > 0 else None)
            continue
        if corpus_period.tokens <= 0:
            append(corpus_period, None)
            continue

        assert corpus_period.start is not None
        assert corpus_period.end is not None
        cursor: int | None = corpus_period.start
        for search_period in dated_search:
            assert search_period.start is not None
            assert search_period.end is not None
            if cursor is None or search_period.end < cursor:
                continue
            if search_period.start > corpus_period.end:
                break
            overlap_start = max(cursor, search_period.start)
            if cursor < overlap_start:
                append(
                    token_distribution.TokenPeriodData(
                        start=cursor,
                        end=token_distribution.shift_period_boundary(overlap_start, granularity, subtract=True),
                        tokens=corpus_period.tokens,
                    ),
                    0,
                )
            overlap_end = min(corpus_period.end, search_period.end)
            append(
                token_distribution.TokenPeriodData(
                    start=overlap_start,
                    end=overlap_end,
                    tokens=corpus_period.tokens,
                ),
                search_period.tokens,
            )
            cursor = (
                None
                if overlap_end == corpus_period.end
                else token_distribution.shift_period_boundary(overlap_end, granularity)
            )
        if cursor is not None:
            append(
                token_distribution.TokenPeriodData(
                    start=cursor,
                    end=corpus_period.end,
                    tokens=corpus_period.tokens,
                ),
                0,
            )
    coalesced: list[_FrequencyPeriodData] = []
    for period in result:
        previous = coalesced[-1] if coalesced else None
        if (
            previous is not None
            and previous.start is not None
            and previous.end is not None
            and period.start == token_distribution.shift_period_boundary(previous.end, granularity)
            and previous.absolute == period.absolute
            and previous.relative == period.relative
        ):
            coalesced[-1] = _FrequencyPeriodData(
                start=previous.start,
                end=period.end,
                absolute=period.absolute,
                relative=period.relative,
            )
        else:
            coalesced.append(period)
    return coalesced


def _frequency_period_sums(
    corpus_periods: list[token_distribution.TokenPeriodData],
    search_periods: list[token_distribution.TokenPeriodData],
) -> FrequencyCounts:
    """Calculate sums using each internal query period once.

    Returns:
        Absolute and relative sums matching the prior time-series semantics.
    """
    absolute = 0
    relative = 0.0
    for search_period in search_periods:
        corpus_period = _containing_token_period(corpus_periods, search_period.start)
        if corpus_period is None or corpus_period.tokens <= 0:
            continue
        absolute += search_period.tokens
        relative += search_period.tokens / corpus_period.tokens * RELATIVE_MULTIPLIER
    return FrequencyCounts(absolute=absolute, relative=relative)


def _time_statistics(
    corpus_periods: list[token_distribution.TokenPeriodData],
    search_periods: list[token_distribution.TokenPeriodData],
    granularity: params.Granularity,
    *,
    combined_total_size: int | None = None,
    cqp_query: str | None = None,
) -> dict[str, Any]:
    """Build one public frequency-time statistics object from internal periods.

    Returns:
        A public statistics dictionary.
    """
    sums = _frequency_period_sums(corpus_periods, search_periods)
    if combined_total_size is not None:
        sums.relative = sums.absolute / combined_total_size * RELATIVE_MULTIPLIER if combined_total_size > 0 else 0.0
    result: dict[str, Any] = {
        "periods": [
            _serialize_frequency_period(period, granularity)
            for period in _frequency_periods(corpus_periods, search_periods, granularity)
        ],
        "sums": sums.model_dump(),
    }
    if cqp_query is not None:
        result["cqp"] = cqp_query
    return result


def _frequency_time_rows(lines: Iterable[str], granularity: params.Granularity) -> Iterable[tuple[int, str, str, int]]:
    """Read and parse raw date spans and counts from CQP output lines.

    Yields:
        The query index, start and end dates, and count from each CQP row.
    """

    def compact_date(date_value: str, time_value: str) -> str:
        date_value = date_value.partition(" ")[0]
        if not date_value:
            return ""
        if date_value.isdigit():
            date_value = date_value.zfill(8)
        return date_value + time_value.partition(" ")[0]

    query_no = 0
    include_time = granularity in {granularity.hour, granularity.minute, granularity.second}
    for line in lines:
        if line == cqp.END_OF_LINE:
            query_no += 1
            continue
        count, values = line.lstrip().split(" ", 1)
        fields = values.strip(" ").split("\t")
        if include_time:
            datefrom, timefrom, dateto, timeto = fields
        else:
            datefrom, dateto = fields
            timefrom = timeto = ""
        yield query_no, compact_date(datefrom, timefrom), compact_date(dateto, timeto), int(count)


def _frequency_time_periods(
    counts: list[Counter[tuple[int, int]]], granularity: params.Granularity
) -> list[list[token_distribution.TokenPeriodData]]:
    """Build hit periods for the main query and each subquery.

    Returns:
        A list of hit period lists in query order.
    """
    return [
        token_distribution.build_token_periods(
            [(start, end, count) for (start, end), count in query_counts.items()], granularity
        )
        for query_counts in counts
    ]


async def _frequencies_time_stream(
    ctx: CtxDep,
    request_state: _FrequencyTimeRequestState,
    granularity: params.GranularityParam = params.Granularity.year,
    strategy: params.StrategyParam = params.TimeStrategy.some_overlaps,
    include_combined: params.IncludeCombinedParam = True,
    include_per_corpus: params.IncludePerCorpusParam = True,
    abort_signal: AbortDep = None,
) -> AsyncIterator[handler.ResponseFragment]:
    """Stream frequency counts over time from prepared request state.

    Yields:
        Progress events and count-result dictionaries.
    """
    frequency_params = request_state.frequency_params

    stream = ctx.common.stream

    df = request_state.effective_date_from
    dt = request_state.effective_date_to

    result: dict[str, Any] = {}
    corpus_results: dict[str, list[dict[str, Any]]] = {}
    if include_per_corpus:
        result["corpora"] = corpus_results
    if ctx.common.debug:
        result["debug"] = {"cqp": frequency_params.cqp_query}

    # Get date range of selected corpora
    corpus_data = request_state.corpus_data
    corpora_copy = frequency_params.corpora.copy()

    if request_state.date_range.date_from and request_state.date_range.date_to:
        assert df is not None
        assert dt is not None
        # Remove corpora not within selected date span
        for c in corpus_data["corpora"]:
            first_date = corpus_data["corpora"][c]["info"].get("first_date")
            last_date = corpus_data["corpora"][c]["info"].get("last_date")
            if first_date and last_date:
                first_date = _parse_corpus_date(first_date)
                last_date = _parse_corpus_date(last_date)

                if not (first_date <= dt and last_date >= df):
                    frequency_params.corpora.remove(c)

    if granularity in {granularity.hour, granularity.minute, granularity.second}:
        group_by = [(v, True) for v in (DATEFROM, TIMEFROM, DATETO, TIMETO)]
    else:
        group_by = [(v, True) for v in (DATEFROM, DATETO)]

    if include_per_corpus:
        # Add zero values for the corpora we removed because of the selected date span
        for c in set(corpora_copy).difference(set(frequency_params.corpora)):
            corpus_results[c] = [
                {"periods": [], "sums": {"absolute": 0, "relative": 0.0}}
                for _ in range(len(frequency_params.subcqp) + 1)
            ]
            for i, c2 in enumerate(corpus_results[c][1:]):
                c2["cqp"] = frequency_params.subcqp[i]

    # Add zero values for the combined results if no corpora are within the selected date span
    if include_combined and not frequency_params.corpora:
        combined_results: list[dict[str, Any]] = [
            {"periods": [], "sums": {"absolute": 0, "relative": 0.0}} for _ in range(len(frequency_params.subcqp) + 1)
        ]
        for i, c in enumerate(combined_results[1:]):
            c["cqp"] = frequency_params.subcqp[i]

        result["combined"] = combined_results
        yield result
        return

    query_count = len(frequency_params.subcqp) + 1
    combined_counts: list[Counter[tuple[int, int]]] = (
        [Counter() for _ in range(query_count)] if include_combined else []
    )
    corpus_search_periods: dict[str, list[list[token_distribution.TokenPeriodData]]] = {}
    total_size = 0

    progress_completed = 0
    if stream:
        yield handler.ProgressEvent(
            completed=0,
            total=len(frequency_params.corpora),
            corpora=frequency_params.corpora,
        )

    limiter = CapacityLimiter(settings.PARALLEL_THREADS)
    send, receive = anyio.create_memory_object_stream(0)

    def count_corpus(
        corpus: str,
    ) -> tuple[list[Counter[tuple[int, int]]], list[list[token_distribution.TokenPeriodData]], int]:
        try:
            lines, _, corpus_size = frequency_query_worker(
                corpus=corpus,
                cqp_query=frequency_params.cqp_query,
                group_by=group_by,
                within=frequency_params.within[corpus],
                expand_prequeries=frequency_params.expand_prequeries,
                use_cache=ctx.common.cache,
                cache_max=settings.CACHE_MAX_STATS,
                abort_signal=abort_signal,
                ctx=ctx,
            )
        except Exception as error:
            if f"Can't find attribute ``{DATEFROM}''" in str(error):
                # A corpus without the date attribute has no hit periods.
                return [Counter() for _ in combined_counts], [], 0
            raise cqp.CQPError(str(error)) from error

        counts: list[Counter[tuple[int, int]]] = [Counter() for _ in range(query_count)]
        for query_no, start, end, count in token_distribution.normalize_token_intervals(
            _frequency_time_rows(lines, granularity), granularity, strategy
        ):
            counts[query_no][start, end] += count
        del lines
        periods = _frequency_time_periods(counts, granularity) if include_per_corpus else []
        return counts if include_combined else [], periods, corpus_size

    async def _worker(corpus: str, send_channel: anyio.abc.ObjectSendStream) -> None:
        async with send_channel:
            if abort_signal and abort_signal.is_set():
                return
            counts, periods, corpus_size = await anyio.to_thread.run_sync(count_corpus, corpus, limiter=limiter)
            await send_channel.send((corpus, counts, periods, corpus_size))

    async with anyio.create_task_group() as tg:
        for c in frequency_params.corpora:
            tg.start_soon(_worker, c, send.clone())

        await send.aclose()  # Close the original send channel

        async for c, counts, periods, corpus_size in receive:
            total_size += corpus_size
            for combined, corpus_counts in zip(combined_counts, counts, strict=True):
                combined.update(corpus_counts)
            if periods:
                corpus_search_periods[c] = periods

            if stream:
                progress_completed += 1
                yield handler.ProgressEvent(
                    completed=progress_completed,
                    total=len(frequency_params.corpora),
                    corpus=c,
                )

    corpus_timedata = await token_distribution.get_token_distribution(
        ctx=ctx,
        corpora=frequency_params.corpora,
        granularity=granularity,
        strategy=strategy,
        no_combined_cache=True,
        validated_date_range=request_state.date_range,
    )

    if include_per_corpus:
        assert corpus_timedata.corpora is not None
        empty_periods: list[list[token_distribution.TokenPeriodData]] = [[] for _ in range(query_count)]
        for c in frequency_params.corpora:
            corpus_periods = corpus_timedata.corpora.get(c, [])
            corpus_results[c] = [
                _time_statistics(
                    corpus_periods,
                    search_periods,
                    granularity,
                    cqp_query=frequency_params.subcqp[i - 1] if i > 0 else None,
                )
                for i, search_periods in enumerate(corpus_search_periods.get(c, empty_periods))
            ]

    if include_combined:
        assert corpus_timedata.combined is not None
        combined_search_periods = await anyio.to_thread.run_sync(_frequency_time_periods, combined_counts, granularity)
        result["combined"] = [
            _time_statistics(
                corpus_timedata.combined,
                search_periods,
                granularity,
                combined_total_size=total_size,
                cqp_query=frequency_params.subcqp[i - 1] if i > 0 else None,
            )
            for i, search_periods in enumerate(combined_search_periods)
        ]

    yield result


@router.get(
    "/frequencies/time",
    response_model=None,
    responses=handler.docs_response(FrequenciesTimeResponse, corpus_authorization=True, cqp_error=True),
    summary="Statistics Over Time",
    description=FREQUENCIES_TIME_DESCRIPTION,
    operation_id="get_frequencies_time",
)
@api_handler
async def frequencies_time_get(
    ctx: QueryCtxDep,
    query: Annotated[FrequenciesTimeQuery, Query()],
    abort_signal: AbortDep = None,
) -> AsyncIterator[handler.ResponseFragment]:
    """Calculate time frequencies for a CQP query.

    Returns:
        The time-frequency result stream.
    """
    return await _frequencies_time(ctx, query.to_request(FrequenciesTimeRequest), abort_signal)


@router.post(
    "/frequencies/time",
    response_model=None,
    responses=handler.docs_response(FrequenciesTimeResponse, corpus_authorization=True, cqp_error=True),
    summary="Statistics Over Time",
    description=FREQUENCIES_TIME_DESCRIPTION,
    operation_id="post_frequencies_time",
)
@api_handler
async def frequencies_time_post(
    ctx: CtxDep, request: FrequenciesTimeRequest, abort_signal: AbortDep = None
) -> AsyncIterator[handler.ResponseFragment]:
    """Calculate time frequencies for a CQP query.

    Returns:
        The time-frequency result stream.
    """
    return await _frequencies_time(ctx, request, abort_signal)


async def _frequencies_time(
    ctx: CtxDep, request: FrequenciesTimeRequest, abort_signal: AbortSignal | None
) -> AsyncIterator[handler.ResponseFragment]:
    """Count occurrences per time period.

    Returns:
        An async iterator yielding count results as dictionaries.
    """
    await auth.check_authorization(request.corpora, ctx)
    request = await query_translation.resolve_search_request(ctx, request)
    assert request.cqp_query is not None
    request_state = await _resolve_frequencies_time_request(
        ctx=ctx,
        corpora=request.corpora,
        cqp_query=request.cqp_query,
        subcqp=request.subcqp,
        within=request.within,
        default_within=request.default_within,
        expand_prequeries=request.expand_prequeries,
        granularity=request.granularity,
        date_from=request.date_from,
        date_to=request.date_to,
        include_per_corpus=request.include_per_corpus,
        include_combined=request.include_combined,
    )
    return _frequencies_time_stream(
        ctx=ctx,
        request_state=request_state,
        granularity=request.granularity,
        strategy=request.strategy,
        include_combined=request.include_combined,
        include_per_corpus=request.include_per_corpus,
        abort_signal=abort_signal,
    )


@dataclass
class _FrequencyCacheKeys:
    """Cache keys for frequency query results."""

    data_key: str
    size_key: str


def _get_frequency_cache_keys(
    corpus: str,
    cqp_query: list[str | list[str]],
    group_by: list[tuple[str, bool]],
    within: str | None,
    ignore_case: Collection[str],
    expand_prequeries: bool,
    mc: MemcachedSyncClient,
) -> _FrequencyCacheKeys:
    """Generate cache keys for a frequency query.

    Args:
        corpus: The corpus name.
        cqp_query: The CQP query.
        group_by: CWB attributes to group by.
        within: The within context.
        ignore_case: CWB attributes to ignore case for.
        expand_prequeries: Whether to expand prequeries.
        mc: The memcached client to use for generating cache prefix.

    Returns:
        A _FrequencyCacheKeys instance with data and size cache keys.
    """
    checksum = utils.get_hash((cqp_query, group_by, within, sorted(ignore_case), expand_prequeries))
    prefix = caching.cache_prefix_sync(mc, corpus)
    return _FrequencyCacheKeys(
        data_key=f"{prefix}:count_data_{checksum}",
        size_key=f"{prefix}:count_size_{checksum}",
    )


def _check_frequency_cache(
    cache_keys: _FrequencyCacheKeys,
    zero_hit_result: Iterable[str],
    mc: MemcachedSyncClient,
) -> tuple[Iterable[str], int, int] | None:
    """Check cache for frequency query results.

    Args:
        cache_keys: The cache keys to check.
        zero_hit_result: The result to return if cache indicates zero hits.
        mc: The memcached client to use for checking the cache.

    Returns:
        Cached result tuple (lines, hits, size) if found, None otherwise.
    """
    cached_size = mc.get(cache_keys.size_key)
    if cached_size is None:
        return None

    corpus_hits, corpus_size = cached_size
    if corpus_hits == 0:
        return zero_hit_result, corpus_hits, corpus_size

    cached_result = mc.get(cache_keys.data_key)
    if cached_result is not None:
        return cached_result, corpus_hits, corpus_size

    return None


def _save_frequency_cache(
    cache_keys: _FrequencyCacheKeys,
    lines: Iterable[str],
    nr_hits: int,
    corpus_size: int,
    cache_max: int,
    mc: MemcachedSyncClient,
) -> tuple[str, ...]:
    """Save frequency query results to cache.

    Args:
        cache_keys: The cache keys to use.
        lines: The result lines to cache.
        nr_hits: Number of hits.
        corpus_size: Size of the corpus.
        cache_max: Maximum number of lines to cache.
        mc: The memcached client to use for saving the cache.

    Returns:
        The lines as a tuple (for consistent return type).
    """
    lines_list = list(lines) if not isinstance(lines, list) else lines
    mc.add(cache_keys.size_key, (nr_hits, corpus_size))

    # Only save actual data if number of lines doesn't exceed the limit
    if len(lines_list) <= cache_max:
        lines_tuple = tuple(lines_list)
        try:
            mc.add(cache_keys.data_key, lines_tuple)
        except CacheError:
            pass
        return lines_tuple
    return tuple(lines_list)


def frequency_query_worker(
    ctx: CtxDep,
    corpus: str,
    cqp_query: list[str | list[str]],
    group_by: list[tuple[str, bool]],
    within: str | None,
    ignore_case: Collection[str] = frozenset(),
    expand_prequeries: bool = True,
    use_cache: bool = False,
    cache_max: int = 0,
    abort_signal: AbortSignal | None = None,
) -> tuple[Iterable[str], int, int]:
    """Worker for counting word and CWB attribute occurrences in a corpus.

    Args:
        ctx: The request context.
        corpus: The corpus to query.
        cqp_query: The CQP query or list of queries.
        group_by: List of tuples specifying CWB attributes to group by and whether each is structural.
        within: The structural context to limit the search to.
        ignore_case: Set of CWB attributes to ignore case for.
        expand_prequeries: Whether to expand pre-queries to the full 'within' context.
        use_cache: Whether to use caching for the query results.
        cache_max: Maximum number of lines to cache.
        abort_signal: An optional event to signal abortion of the operation.

    Returns:
        A tuple containing:
            - An iterable of result lines from the CQP query.
            - The number of hits in the corpus.
            - The size of the corpus.
    """
    if isinstance(cqp_query[-1], list):
        subcqp = cqp_query[-1]
        base_cqp: list[str] = cast(list[str], cqp_query[:-1])
    else:
        subcqp = None
        base_cqp = cast(list[str], cqp_query)

    cache_keys: _FrequencyCacheKeys | None = None
    if use_cache and ctx.cache:
        cache_keys = _get_frequency_cache_keys(
            corpus, cqp_query, group_by, within, ignore_case, expand_prequeries, ctx.cache.sync
        )
        zero_hit_result = [cqp.END_OF_LINE] * len(subcqp) if subcqp else []
        cached = _check_frequency_cache(cache_keys, zero_hit_result, ctx.cache.sync)
        if cached is not None:
            return cached

    optimize = True
    cqp_params: CQPParams = {"within": within}

    cmd = [f"{corpus.upper()};"]
    cqp_params_temp: CQPParams = {}
    for i, c in enumerate(base_cqp):
        cqp_params_temp = cqp_params.copy()
        pre_query = i + 1 < len(base_cqp)

        if pre_query and expand_prequeries:
            cqp_params_temp["expand"] = "to " + cast(str, within)

        if optimize:
            cmd += cqp.optimize_query(c, cqp_params_temp, find_match=(not pre_query))[1]
        else:
            cmd += cqp.make_query(cqp.make_cqp(c, **cqp_params_temp))

        if pre_query:
            cmd += ["Last;"]

    cmd += ["size Last;"]
    cmd += ["info; .EOL.;"]

    # TODO: Match targets in a better way
    has_target = any(re.search(r"(?:^|[ ()\]])@(?:\w+:)?\[", x) for x in base_cqp)

    cmd += [
        """tabulate Last {} > "| sort | uniq -c | sort -nr";""".format(
            ", ".join(
                "{} {}{}".format(
                    "target" if has_target else ("match" if g[1] else "match .. matchend"),
                    g[0],
                    " %c" if g[0] in ignore_case else "",
                )
                for g in group_by
            )
        )
    ]

    if subcqp:
        cmd += ["mainresult=Last;"]
        if "expand" in cqp_params_temp:
            del cqp_params_temp["expand"]
        for c in subcqp:
            cmd += [".EOL.;"]
            cmd += ["mainresult;"]
            cmd += cqp.optimize_query(c, cqp_params_temp, find_match=True)[1]
            cmd += [
                """tabulate Last {} > "| sort | uniq -c | sort -nr";""".format(
                    ", ".join(f"match .. matchend {g[0]}" for g in group_by)
                )
            ]

    cmd += ["exit;"]

    lines = ctx.cwb.run_cqp(cmd, abort_signal=abort_signal)

    # Skip CQP version
    next(lines)

    # Size of the query result
    nr_hits = int(next(lines))

    # Get corpus size
    corpus_size = 0
    for line in lines:
        if line.startswith("Size:"):
            _, corpus_size = line.split(":")
            corpus_size = int(corpus_size.strip())
        elif line == cqp.END_OF_LINE:
            break

    if cache_keys is not None:
        lines = _save_frequency_cache(cache_keys, lines, nr_hits, corpus_size, cache_max, ctx.cache.sync)

    return lines, nr_hits, corpus_size


def simple_frequency_query_worker(
    ctx: CtxDep,
    corpus: str,
    cqp_query: list[str | list[str]],
    group_by: list[tuple[str, bool]],
    within: str | None = None,
    ignore_case: Collection[str] = frozenset(),
    expand_prequeries: bool = True,
    use_cache: bool = False,
    cache_max: int = 0,
    abort_signal: AbortSignal | None = None,
) -> tuple[Iterable[str], int, int]:
    """Perform a simple count query for all values of the given CWB attributes.

    This is used for simple statistics queries where we can use cwb-scan-corpus. Currently, the CQP query is ignored,
    and all tokens in the corpus are counted.

    Args:
        ctx: The request context.
        corpus: The corpus to query.
        cqp_query: The CQP query or list of queries.
        group_by: List of tuples specifying CWB attributes to group by and whether each is structural.
        within: The structural context to limit the search to. Unused in simple count queries.
        ignore_case: Collection of CWB attributes to ignore case for.
        expand_prequeries: Whether to expand pre-queries to the full 'within' context. Unused in simple count queries.
        use_cache: Whether to use caching for the query results.
        cache_max: Maximum number of lines to cache.
        abort_signal: An optional event to signal abortion of the operation.

    Returns:
        A tuple containing:
            - A list of result lines from the CQP query.
            - The number of hits in the corpus.
            - The size of the corpus.
    """
    cache_keys: _FrequencyCacheKeys | None = None
    if use_cache and ctx.cache:
        cache_keys = _get_frequency_cache_keys(
            corpus, cqp_query, group_by, within, ignore_case, expand_prequeries, ctx.cache.sync
        )
        cached = _check_frequency_cache(cache_keys, [], ctx.cache.sync)
        if cached is not None:
            return cached

    lines = list(ctx.cwb.run_cwb_scan(corpus.upper(), [g[0] for g in group_by], abort_signal=abort_signal))
    nr_hits = 0

    ic_index = []
    new_lines = {}
    if ignore_case:
        ic_index = [i for i, g in enumerate(group_by) if g[0] in ignore_case]

    for i, line in enumerate(lines):
        c, v = line.split("\t", 1)
        nr_hits += int(c)

        if ic_index:
            v = "\t".join(vv.lower() if j in ic_index else vv for j, vv in enumerate(v.split("\t")))
            new_lines[v] = new_lines.get(v, 0) + int(c)
        else:
            # Convert result to the same format as the regular CQP count
            lines[i] = f"{c} {v}"

    if ic_index:
        lines = []
        for v, c in new_lines.items():
            # Convert result to the same format as the regular CQP count
            lines.append(f"{c} {v}")

    if cache_keys is not None:
        lines = _save_frequency_cache(cache_keys, lines, nr_hits, nr_hits, cache_max, ctx.cache.sync)

    # Corpus size equals number of hits since we count all tokens
    return lines, nr_hits, nr_hits
