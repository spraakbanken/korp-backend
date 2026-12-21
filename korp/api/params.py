"""Common parameter type aliases for Korp routes."""

from enum import StrEnum
from typing import Annotated, TypeAlias

from fastapi import Query
from pydantic import AfterValidator, BeforeValidator, Field, StringConstraints
from pydantic.json_schema import SkipJsonSchema

from korp import utils

NonEmptyString: TypeAlias = Annotated[str, StringConstraints(min_length=1)]
Attribute: TypeAlias = Annotated[str, StringConstraints(pattern=rf"^{utils.CQP_IDENTIFIER_PATTERN}$")]

# IDs of aligned corpora are joined with a pipe character.
_CORPUS_SELECTION_PATTERN = rf"{utils.CQP_IDENTIFIER_PATTERN}(?:\|{utils.CQP_IDENTIFIER_PATTERN})*"

CorpusId: TypeAlias = Annotated[
    str,
    StringConstraints(pattern=rf"^{_CORPUS_SELECTION_PATTERN}$"),
    BeforeValidator(lambda value: value.strip() if isinstance(value, str) else value),
]

CorporaParam: TypeAlias = Annotated[
    list[CorpusId],
    Query(
        description=("Corpus ids to query. Corpus ids are case-insensitive and normalized to lowercase."),
        examples=[["romi", "suc3"]],
        min_length=1,
    ),
    BeforeValidator(utils.split_csv),
    AfterValidator(lambda v: sorted({utils.normalize_corpus_id(x) for x in v})),
]

CQPParam: TypeAlias = Annotated[
    list[NonEmptyString],
    Query(
        description=(
            "CQP query or queries to run. Repeat the `cqp` parameter to perform several queries in sequence; each "
            "query is executed on the result of the previous query, in the order it appears in the request."
        ),
        alias="cqp",
        json_schema_extra={"explode": True},  # Document as a repeated query parameter rather than a CSV list.
        examples=[['[word="flower"]'], ['[word="flower"]', '[pos="NN"]']],
        min_length=1,
    ),
]

OptionalCQPParam: TypeAlias = Annotated[
    Annotated[list[NonEmptyString], Field(min_length=1)] | SkipJsonSchema[None],
    Query(
        alias="cqp",
        json_schema_extra={"explode": True},
        description=(
            "CQP query or queries to run. Repeat the `cqp` parameter to perform several queries in sequence; each "
            "query is executed on the result of the previous query, in the order it appears in the request."
        ),
        examples=[['[word="flower"]'], ['[word="flower"]', '[pos="NN"]']],
    ),
]

TranslationQueryParam: TypeAlias = Annotated[
    NonEmptyString | SkipJsonSchema[None],
    Query(description="One query in an explicitly selected alternative language. Mutually exclusive with CQP queries."),
]

QueryLanguageParam: TypeAlias = Annotated[
    NonEmptyString | SkipJsonSchema[None],
    Query(description="Query language for the alternative query. Required when an alternative query is supplied."),
]

TranslationQueriesParam: TypeAlias = Annotated[
    Annotated[list[NonEmptyString], Field(min_length=1)] | SkipJsonSchema[None],
    Query(
        json_schema_extra={"explode": True},
        description=(
            "One or more queries in explicitly selected alternative languages. Mutually exclusive with CQP queries. "
            "Repeat for multiple values."
        ),
    ),
]

QueryLanguagesParam: TypeAlias = Annotated[
    Annotated[list[NonEmptyString], Field(min_length=1)] | SkipJsonSchema[None],
    Query(
        json_schema_extra={"explode": True},
        description=(
            "Query languages for the alternative query parameters. One value applies to all queries; otherwise supply "
            "one per query in order. Repeat for multiple values."
        ),
    ),
]

# For within parameters, CQP accepts a distance and/or a structural attribute. An empty value disables the boundary.
# Within values can be quoted with backticks to avoid collision with CQP keywords.
_WITHIN_ATTRIBUTE_PATTERN = rf"(?:{utils.CQP_IDENTIFIER_PATTERN}|`{utils.CQP_IDENTIFIER_PATTERN}`)"
_WITHIN_VALUE_PATTERN = rf"\s*(?:\+?[0-9]+(?:\s*{_WITHIN_ATTRIBUTE_PATTERN})?|{_WITHIN_ATTRIBUTE_PATTERN})?\s*"
WithinValue: TypeAlias = Annotated[str, StringConstraints(pattern=rf"^{_WITHIN_VALUE_PATTERN}$")]

DefaultWithinParam: TypeAlias = Annotated[
    WithinValue | SkipJsonSchema[None],
    Query(
        description=(
            "Default structural unit that query matches must stay inside, for example `sentence` or `text`. This "
            "prevents matches and expanded prequery results from crossing structural boundaries."
        ),
        examples=["sentence"],
    ),
]

WithinParam: TypeAlias = Annotated[
    list[Annotated[str, StringConstraints(pattern=rf"^\s*{_CORPUS_SELECTION_PATTERN}\s*:{_WITHIN_VALUE_PATTERN}$")]]
    | SkipJsonSchema[None],
    Query(
        description=(
            "Per-corpus structural unit that query matches must stay inside, overriding `default_within` for the "
            "specified corpora. Each value uses `CORPUS:structure`."
        ),
        examples=[["romi:paragraph", "suc3:sentence"]],
    ),
    BeforeValidator(utils.split_csv),
]

# A context value is one or more context parts `<number> <unit>` separated by slashes, for example `3 line/1 sentence`.
_CONTEXT_PART_PATTERN = rf"\d+\s+{utils.CQP_IDENTIFIER_PATTERN}"
_CONTEXT_VALUE_PATTERN = rf"{_CONTEXT_PART_PATTERN}(?:\s*/\s*{_CONTEXT_PART_PATTERN})*"

DefaultContextParam: TypeAlias = Annotated[
    Annotated[str, StringConstraints(pattern=rf"^{_CONTEXT_VALUE_PATTERN}$")] | SkipJsonSchema[None],
    Query(
        description=(
            "Default context to return around each match. Use `<number> <unit>`, such as `10 words` for token-based "
            "context or `1 sentence` for structural context. Multiple context limits can be combined using `/`, in "
            "which case the returned context is restricted by all applicable limits. For example, "
            "`10 words/1 sentence` returns up to ten tokens on each side of the match without extending beyond the "
            "matching sentence. Limits can be specified in any order, but when combining only structural limits, "
            "preferably list the smallest context first, as in `3 line/1 sentence`, for better performance. If the "
            "corpus lacks the structure specified by the first limit, the next limit whose structure is available "
            "in the corpus is used instead, or `10 words` if none of the specified structures are available. "
            "A structural limit may have no effect in passages where the corresponding annotation is absent. "
            "Character-based context, such as `20 chars`, is not supported."
        ),
        examples=["10 words", "1 sentence", "1 paragraph", "10 words/1 sentence", "3 line/1 sentence"],
    ),
]

CorpusContext: TypeAlias = Annotated[
    str, StringConstraints(pattern=rf"^{_CORPUS_SELECTION_PATTERN}:{_CONTEXT_VALUE_PATTERN}$")
]

ContextParam: TypeAlias = Annotated[
    list[CorpusContext] | SkipJsonSchema[None],
    Query(
        description=(
            "Per-corpus context to return around each match, overriding `default_context` for the specified corpora. "
            "Each value uses `CORPUS:<context>`, where `<context>` is as in `default_context`."
        ),
        examples=[["romi:1 sentence", "suc3:10 word"], ["romi:2 sentence/1 paragraph"]],
    ),
    BeforeValidator(utils.split_csv),
]

ExpandPrequeriesParam: TypeAlias = Annotated[
    bool,
    Query(
        description=(
            "When several `cqp` parameters are supplied, choose whether each intermediate result should be expanded "
            "to its containing `within` context before the next query is executed. Enabled by default; disabling it "
            "runs the next query only on the exact tokens matched by the previous query."
        )
    ),
]

DateValue: TypeAlias = Annotated[
    str,
    StringConstraints(pattern=r"^(\d{8}(\d{6})?|\d{4}-\d{2}-\d{2}([T ]\d{2}:\d{2}:\d{2})?)$"),
]

_DATE_FORMATS = "YYYY-MM-DDTHH:MM:SS, YYYY-MM-DD HH:MM:SS, YYYY-MM-DD, YYYYMMDDHHMMSS, or YYYYMMDD."

DateFromParam: TypeAlias = Annotated[
    DateValue | SkipJsonSchema[None],
    Query(
        description=(
            "Start date/time for filtering, inclusive. Must be used together with `date_to`. "
            f"Accepted formats: {_DATE_FORMATS}"
        ),
        examples=["2020-01-01T00:00:00", "2020-01-01"],
    ),
]

DateToParam: TypeAlias = Annotated[
    DateValue | SkipJsonSchema[None],
    Query(
        description=(
            "End date/time for filtering, inclusive. Must be used together with `date_from`. "
            f"Accepted formats: {_DATE_FORMATS}"
        ),
        examples=["2020-12-31T23:59:59", "2020-12-31"],
    ),
]


class Granularity(StrEnum):
    """Allowed granularities for time-related routes."""

    year = "year"
    month = "month"
    day = "day"
    hour = "hour"
    minute = "minute"
    second = "second"


GranularityParam: TypeAlias = Annotated[
    Granularity,
    Query(description=("Time resolution for returned buckets: `year`, `month`, `day`, `hour`, `minute`, or `second`.")),
]


TIME_STRATEGY_DESCRIPTION = """The `strategy` parameter controls how dated material is matched to requested time spans
and to the result buckets created by `granularity`. It affects both date filtering and which tokens contribute to each
time-series data point.

This matters when the material is dated more coarsely than the requested span. For example, if a text is dated only as
`2005`, should it contribute to a query limited to `2005-01-01` through `2005-01-31`?

In the rules below, the material time span is the date span stored for a text. The result time span is either the
`date_from`/`date_to` filter or one generated result bucket, such as all of `2015` for `granularity=year` or January
2015 for `granularity=month`.

Let `t1` and `t2` be the start and end of the material time span, and `r1` and `r2` the start and end of the result time
span:

- `some_overlaps`: include material when either span fully contains the other:
  `(t1 >= r1 AND t2 <= r2) OR (t1 <= r1 AND t2 >= r2)`.
- `all_overlaps`: include material when the spans overlap in any way: `t1 <= r2 AND t2 >= r1`.
- `strict`: include material only when the material span is fully contained by the result span:
  `t1 >= r1 AND t2 <= r2`.
"""


class TimeStrategy(StrEnum):
    """Allowed strategies for timespan matching."""

    some_overlaps = "some_overlaps"
    all_overlaps = "all_overlaps"
    strict = "strict"


StrategyParam: TypeAlias = Annotated[
    TimeStrategy,
    Query(
        description=(
            "Date-span matching strategy for time-based routes. `some_overlaps` includes material when either the "
            "material span contains the result period or the result period contains the material span; `all_overlaps` "
            "includes any material span that overlaps the result period; `strict` includes only material spans "
            "contained by the result period."
        )
    ),
]

ExcludeUndefinedCorporaParam: TypeAlias = Annotated[
    bool,
    Query(
        description=(
            "Whether to leave out of `corpora` and `protected_corpora` the corpora that have a registry file but "
            "whose data Corpus Workbench cannot read. Protected corpora without a registry file are kept. The check "
            "selects every corpus in CQP, which makes the request slower when there are many corpora, so it is "
            "disabled by default. The result is cached if caching is enabled, and the cached result is updated only "
            "when the cache is refreshed after a registry or `.info` file has changed."
        )
    ),
]
ReportUndefinedCorporaParam: TypeAlias = Annotated[
    bool,
    Query(
        description=(
            "Whether to list undefined corpora in `undefined_corpora` and return information about the other "
            "requested corpora, instead of returning an error if any requested corpus is undefined. A corpus is "
            "undefined if it has no registry file, if Corpus Workbench cannot read its data or if its id is not valid "
            "in CQP."
        )
    ),
]

IncludeCombinedParam: TypeAlias = Annotated[
    bool,
    Query(description="Whether to include results merged across all selected corpora in the `combined` field."),
]
IncludePerCorpusParam: TypeAlias = Annotated[
    bool,
    Query(description="Whether to include separate results for each selected corpus in the `corpora` field."),
]

SplitParam: TypeAlias = Annotated[
    list[Attribute] | SkipJsonSchema[None],
    Query(
        description=(
            "Set-valued CWB attributes whose values should be split on `|` before counting. "
            "Each split value is treated as a separate value in the result. Empty sets and missing structural "
            "annotations are counted together as an empty-string value."
        ),
        examples=[["sense"], ["text_topic", "sense"]],
    ),
    BeforeValidator(utils.split_csv),
]
