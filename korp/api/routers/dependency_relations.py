"""Routes for dependency relation queries."""

import asyncio
import math
import operator
import time
from collections import Counter, defaultdict
from collections.abc import AsyncIterator, Container, Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import date
from enum import StrEnum
from typing import Annotated, Any, Literal, TypeAlias, TypedDict, cast

from fastapi import APIRouter, Query
from pydantic import BeforeValidator, Field, StringConstraints
from pydantic.json_schema import SkipJsonSchema
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from korp import auth, caching, utils
from korp.api import params, schemas
from korp.api.requests import QueryRequestModel, RequestModel
from korp.api.routers import info
from korp.config import settings
from korp.dependencies import AbortDep, AbortSignal, CtxDep, QueryCtxDep
from korp.handler import APIValidationError, ProgressEvent, ResponseFragment, api_handler, docs_response
from korp.memcached import CacheError

from . import concordance, token_distribution

router = APIRouter(tags=["Dependency Relations"])


# (role, head_string, head_pos, relation, dependent_string, dependent_pos, dependent_extra)
RelationKey = tuple[str, str, str, str, str, str, str]


class _OverallRelationEntry(TypedDict):
    key: RelationKey
    role: str
    relation: str
    head: str
    head_pos: str
    dependent: str
    dependent_pos: str
    dependent_extra: str
    freq: int
    freq_relative: float
    mi: float
    rmi: float
    sources: list[str]


class _PeriodBucket(TypedDict):
    period_start: int | None
    period_end: int | None
    freq_sum: int
    head_rel_sum: int
    dep_rel_sum: int
    rel_sum: int
    corpus_size_sum: int
    sources: set[str]


RMI_MULTIPLIER = 1_000
FREQ_RELATIVE_MULTIPLIER = 1_000_000
SPLIT_SUFFIX = "_yearly"


class TermType(StrEnum):
    """Type of the queried term."""

    word = "word"
    lexeme = "lexeme"


class PeriodAlign(StrEnum):
    """Allowed period alignment values."""

    oldest = "oldest"
    newest = "newest"


class MaxScope(StrEnum):
    """How max-result limiting is scoped."""

    overall = "overall"
    per_period = "per_period"


class DependencyRelationMeasure(StrEnum):
    """Available types of measures to include in the response."""

    freq = "freq"
    freq_relative = "freq_relative"
    mi = "mi"
    rmi = "rmi"


DEPENDENCY_RELATIONS_DESCRIPTION = """Get dependency relations for a word or lexeme.

The route looks up dependency relations where the requested value occurs as either the head or the dependent. Each
relation row identifies the head, dependency relation, dependent, part-of-speech tags, optional dependent prefix, and
source ids that can be passed to `/dependency-relations/sentences`.

The statistical measures included in each row are controlled by `measures`. `freq` is the absolute relation frequency,
`freq_relative` is the relation frequency per million tokens, `mi` is lexicographer's mutual information, and `rmi` is
relative MI.

By default `/dependency-relations` returns overall relation statistics. Set `include_time=true` to also include
time-sliced data in `periods`; use `/dependency-relations/time` when you only want the time-sliced view.

When `stream=true`, this route emits `progress` events. Each event reports the number of completed and total work items,
along with the corpus whose processing just finished.

### Example

Get dependency relations for the lexeme `ge..vb.1`:

`/dependency-relations?term=ge..vb.1&term_type=lexeme&corpora=romi`
"""

DEPENDENCY_RELATIONS_TIME_DESCRIPTION = """Get dependency relations grouped by year or multi-year period.

The response groups rows and their token totals in `periods` records. Dated records have inclusive ISO 8601 `start` and
`end` boundaries; undated material has `dated: false` and no boundaries.

Use `period_size` and `period_align` to control how years are grouped. `max_scope=per_period` applies `max_results`
inside each period; `max_scope=overall` first selects the top overall relations and then returns time data only for
those relations.

When `stream=true`, this route emits `progress` events. Each event reports the number of completed and total work items,
along with the corpus whose processing just finished.
"""

DEPENDENCY_RELATIONS_SENTENCES_DESCRIPTION = """Return KWIC sentences containing dependency relation sources.

Use the `sources` ids returned by `/dependency-relations` as the `sources` collection to retrieve the
corpus sentences where those relation instances occur. The sentence rows use the same KWIC structure as `/concordance`,
with the relation span highlighted as the match.

The response includes `total_hits`, `hits_by_corpus`, `corpus_order`, and `kwic`. Counts refer to relation occurrences,
so the same sentence can appear more than once with different highlighted spans.
Use `offset` and `limit` for pagination.
"""

DEPENDENCY_RELATIONS_TIME_SENTENCES_DESCRIPTION = """Return KWIC sentences for time-sliced dependency relation sources.

This is the sentence lookup companion to `/dependency-relations/time`. It returns the same KWIC-style structure as
`/dependency-relations/sentences`.
"""

TermParam: TypeAlias = Annotated[
    str,
    Query(
        description="Word form or lexeme to look up. Use `term_type=lexeme` when the value is a lexeme.",
        examples=["ge..vb.1", "är"],
    ),
]

TermTypeParam: TypeAlias = Annotated[
    TermType,
    Query(
        alias="term_type",
        description="Interpret `term` as a plain word form or as a lexeme.",
    ),
]

MinFreqParam: TypeAlias = Annotated[
    Annotated[int, Field(ge=0)] | SkipJsonSchema[None],
    Query(
        description="Minimum absolute relation frequency. Omit the parameter to use no frequency cutoff.",
        examples=[5],
    ),
]

MaxResultsParam: TypeAlias = Annotated[
    int,
    Query(
        description="Maximum number of rows to return for each relation label and direction. Use `0` for no limit.",
        ge=0,
        examples=[15],
    ),
]

RelationsSortParam: TypeAlias = Annotated[
    DependencyRelationMeasure,
    Query(description="Measure used for sorting and for selecting rows when `max_results` applies."),
]

RelationsIncludeTimeParam: TypeAlias = Annotated[
    bool,
    Query(description="Whether `/dependency-relations` should include time-sliced results in `periods`."),
]

PeriodSizeParam: TypeAlias = Annotated[
    int,
    Query(
        ge=1,
        description="Number of years per time bucket. Use `1` for yearly output.",
        examples=[1, 5],
    ),
]

PeriodAlignParam: TypeAlias = Annotated[
    PeriodAlign,
    Query(
        description=(
            "How multi-year buckets are aligned when the available range is not evenly divisible by `period_size`: "
            "`newest` anchors buckets to the newest year, while `oldest` anchors them to the oldest year."
        )
    ),
]

YearParam: TypeAlias = Annotated[
    Annotated[int, Field(ge=0)] | SkipJsonSchema[None],
    Query(
        description="Inclusive year filter for time-sliced relation data.",
        examples=[2018],
    ),
]

IncludeOverallParam: TypeAlias = Annotated[
    bool,
    Query(description="Whether to include overall relation rows in `relations` in addition to time-sliced data."),
]

MaxScopeParam: TypeAlias = Annotated[
    MaxScope,
    Query(
        description=(
            "How `max` is applied when time-sliced data is requested: `per_period` selects top rows independently "
            "inside each period, while `overall` selects top overall rows first."
        )
    ),
]

MeasuresParam: TypeAlias = Annotated[
    Sequence[DependencyRelationMeasure],
    Query(
        description=(
            "Measures to include on each relation row. The relation identifiers and `sources` are always included."
        ),
        examples=[["freq", "mi"], ["freq", "freq_relative", "mi", "rmi"]],
    ),
    BeforeValidator(utils.split_csv),
]

RelationsOffsetParam: TypeAlias = Annotated[
    int,
    Query(description="Number of sentence rows to skip before returning results.", ge=0, examples=[0]),
]

RelationsLimitParam: TypeAlias = Annotated[
    int,
    Query(description="Maximum number of sentence rows to return.", ge=1, examples=[10]),
]

RelationsStructAttributesParam: TypeAlias = Annotated[
    list[params.Attribute],
    Query(
        description=(
            "Structural CWB attributes (usually sentence or document annotations) to include "
            "for each KWIC row. `sentence_id` is always included."
        ),
        examples=[["text_title", "text_author"]],
    ),
    BeforeValidator(utils.split_csv),
]


class RelationRow(schemas.ResponseModel):
    """A dependency relation row."""

    head: str = Field(..., description="Head word form or lexeme.", examples=["cat"])
    head_pos: str = Field(..., description="Part of speech for the head.", examples=["NN"])
    relation: str = Field(..., description="Dependency relation label.", examples=["AT"])
    dependent: str = Field(..., description="Dependent word form or lexeme.", examples=["black"])
    dependent_pos: str = Field(..., description="Part of speech for the dependent.", examples=["JJ"])
    dependent_extra: str = Field(..., description="Dependent prefix or extra string data.", examples=[""])
    sources: list[str] = Field(
        ...,
        description=(
            "Source ids for retrieving example sentences. Use `/dependency-relations/sentences` for overall relation "
            "rows and `/dependency-relations/time/sentences` for time-sliced relation rows."
        ),
        examples=[["romi:253662"]],
    )
    freq: int | SkipJsonSchema[None] = Field(None, description="Absolute relation frequency.", examples=[5])
    freq_relative: float | SkipJsonSchema[None] = Field(
        None,
        description="Relation frequency per one million corpus tokens.",
        examples=[2.13],
    )
    mi: float | SkipJsonSchema[None] = Field(
        None,
        description="Lexicographer's mutual information score.",
        examples=[17.326],
    )
    rmi: float | SkipJsonSchema[None] = Field(None, description="Relative MI score.", examples=[0.91])


class RelationsRange(schemas.ResponseModel):
    """Year range covered by time-sliced relation output."""

    start: int = Field(..., description="First year covered by the returned time range.", examples=[2010])
    end: int = Field(..., description="Last year covered by the returned time range.", examples=[2020])


class RelationsPeriod(schemas.ResponseModel):
    """Dependency relations and token count for a dated period."""

    start: date = Field(..., description="Inclusive ISO 8601 start boundary.", examples=["2010-01-01"])
    end: date = Field(..., description="Inclusive ISO 8601 end boundary.", examples=["2011-12-31"])
    tokens: int = Field(..., description="Total corpus tokens in the period.", examples=[123456])
    relations: list[RelationRow] = Field(..., description="Dependency relation rows for the period.")


class UndatedRelationsPeriod(schemas.ResponseModel):
    """Dependency relations and token count for undated material."""

    dated: Literal[False] = Field(..., description="Always false for undated material.")
    tokens: int = Field(..., description="Total undated corpus tokens.", examples=[42])
    relations: list[RelationRow] = Field(..., description="Dependency relation rows for undated material.")


RelationsPeriodRecord: TypeAlias = RelationsPeriod | UndatedRelationsPeriod


class RelationsResponse(schemas.CommonResponse):
    """Response model for `/dependency-relations` and `/dependency-relations/time` routes."""

    relations: list[RelationRow] | SkipJsonSchema[None] = Field(
        None,
        description="Overall relation rows. Included when overall relation output is requested.",
    )
    periods: list[RelationsPeriodRecord] | SkipJsonSchema[None] = Field(
        None,
        description=(
            "Time period records containing token totals and relation rows. Included when `include_time=true` on "
            "`/dependency-relations` or when using `/dependency-relations/time`."
        ),
    )
    range: RelationsRange | SkipJsonSchema[None] = Field(
        None,
        description="Dated year range covered by the time-sliced output.",
    )
    period_size: int | SkipJsonSchema[None] = Field(
        None,
        description="Requested number of years represented by each dated period.",
        examples=[1],
    )


class RelationsSentencesResponse(schemas.CommonResponse):
    """Response model for relation sentence lookup routes."""

    total_hits: int = Field(..., description="Total number of matching relation occurrences.")
    hits_by_corpus: dict[str, int] = Field(
        ...,
        description="Number of matching relation occurrences per corpus.",
        examples=[{"romi": 3}],
    )
    corpus_order: list[str] = Field(
        ...,
        description="Order in which corpora are represented in the KWIC rows.",
        examples=[["romi"]],
    )
    kwic: list[concordance.KWICRow] = Field(
        ...,
        description="KWIC sentence rows using the same row structure as `/concordance`.",
    )


def _calc_freq_relative(freq: int, corpus_size: int) -> float:
    """Return frequency per million tokens."""
    if corpus_size <= 0:
        return 0.0
    return FREQ_RELATIVE_MULTIPLIER * freq / corpus_size


def _calc_rmi(mi_value: float, rel_freq: int) -> float:
    """Return relative MI."""
    if rel_freq <= 0:
        return 0.0
    return RMI_MULTIPLIER * mi_value / rel_freq


def _calc_mi(freq: int, head_rel_freq: int, dep_rel_freq: int, rel_freq: int) -> float:
    """Calculate mutual information value.

    Args:
        freq: The frequency of the relation triple.
        head_rel_freq: The frequency of the head-relation pair.
        dep_rel_freq: The frequency of the dep-relation pair.
        rel_freq: The total frequency of the relation.

    Returns:
        The MI value, or 0.0 if any frequency is zero.
    """
    if freq <= 0 or head_rel_freq <= 0 or dep_rel_freq <= 0 or rel_freq <= 0:
        return 0.0
    return freq * math.log2((rel_freq * freq) / (head_rel_freq * dep_rel_freq))


def _relation_output(
    entry: Mapping[str, Any], measures: Container[DependencyRelationMeasure]
) -> dict[str, str | int | float]:
    """Build the standard relation output dictionary.

    Args:
        entry: Dictionary containing relation data.
        measures: Set of measures to include in the output.

    Returns:
        Dictionary with the standard output fields.
    """
    output: dict[str, str | int | float] = {
        "head": entry["head"],
        "head_pos": entry["head_pos"],
        "relation": entry["relation"],
        "dependent": entry["dependent"],
        "dependent_pos": entry["dependent_pos"],
        "dependent_extra": entry["dependent_extra"],
        "sources": entry["sources"],
    }
    if DependencyRelationMeasure.freq in measures:
        output["freq"] = entry["freq"]
    if DependencyRelationMeasure.freq_relative in measures:
        output["freq_relative"] = entry["freq_relative"]
    if DependencyRelationMeasure.mi in measures:
        output["mi"] = entry["mi"]
    if DependencyRelationMeasure.rmi in measures:
        output["rmi"] = entry["rmi"]
    return output


def _table_names(corpus: str, *, split: bool) -> dict[str, str]:
    """Return the table names for a corpus.

    Args:
        corpus: Corpus identifier.
        split: If `True`, return the per-year (split) table names; otherwise overall tables.
    """
    prefix = f"{settings.DB_DEPENDENCY_RELATIONS_TABLE_PREFIX}_{corpus.upper()}"
    main_prefix = f"{prefix}{SPLIT_SUFFIX}" if split else prefix
    return {
        "strings": f"{prefix}_strings",  # Shared between split and overall
        "main": main_prefix,
        "head_rel": f"{main_prefix}_head_rel",
        "dep_rel": f"{main_prefix}_dep_rel",
        "rel": f"{main_prefix}_rel",
    }


def _lexeme_clause(lexeme: bool, *, second: bool = False) -> str:
    """Return SQL clause for lexeme or word form selection.

    Args:
        lexeme: If `True`, select lexemes; if `False`, select word forms.
        second: If `True`, generate clause for the second query (dep); if `False`, for the first (head).

    Returns:
        SQL clause as a string.
    """
    if lexeme:
        return " f.bfhead = 1 AND f.bfdep = 1"
    if second:
        return " f.wfdep = 1"
    return " f.wfhead = 1"


def _year_clause(
    column: str,
    start_year: int | None,
    end_year: int | None,
    *,
    prefix: str,
) -> tuple[str, dict[str, int]]:
    """Return SQL clause for year range selection.

    Args:
        column: The column name to apply the year constraints to.
        start_year: The start year (inclusive) or `None`.
        end_year: The end year (inclusive) or `None`.
        prefix: Prefix for parameter names to avoid collisions.

    Returns:
        A tuple containing the SQL clause as a string and a dictionary of parameters.
    """
    clauses: list[str] = []
    params: dict[str, int] = {}
    if start_year is not None:
        param_name = f"{prefix}_start_year"
        clauses.append(f"{column} >= :{param_name}")
        params[param_name] = start_year
    if end_year is not None:
        param_name = f"{prefix}_end_year"
        clauses.append(f"{column} <= :{param_name}")
        params[param_name] = end_year
    if not clauses:
        return "", params
    combined = " AND ".join(clauses)
    return f"({column} IS NULL OR ({combined}))", params


def _build_overall_triples_query(
    corpus: str,
    *,
    lexeme: bool,
    min_freq: int | None = None,
) -> tuple[str, dict[str, object]]:
    """Build combined SQL query for overall relations (no year splitting).

    Args:
        corpus: The corpus name.
        lexeme: If `True`, select lexemes; if `False`, select word forms.
        min_freq: Minimum frequency filter or `None` (no minimum).

    Returns:
        A tuple containing the SQL query as a string and a dictionary of parameters.
    """
    tables = _table_names(corpus, split=False)
    strings = tables["strings"]
    main = tables["main"]
    rel_table = tables["rel"]
    head_rel = tables["head_rel"]
    dep_rel = tables["dep_rel"]
    corpus_label = utils.sql_escape(corpus)
    freq_clause = ""
    params: dict[str, object] = {}
    if min_freq is not None:
        freq_clause = " AND f.freq >= :min_freq"
        params["min_freq"] = min_freq

    def _role_select(role: Literal["head", "dep"]) -> str:
        """Build one half of the UNION ALL for a given role.

        Returns:
            SQL SELECT statement for the given role.
        """
        term_alias = "s1" if role == "head" else "s2"
        other_alias = "s2" if role == "head" else "s1"
        join_col = role  # "head" or "dep"
        other_col = "dep" if role == "head" else "head"
        lc = f"AND{_lexeme_clause(lexeme, second=(role == 'dep'))}"
        return f"""
    SELECT STRAIGHT_JOIN
        '{role}' AS role,
        f.id AS relation_id,
        f.rel,
        f.head,
        s1.string AS head_string,
        s1.stringextra AS head_extra,
        s1.pos AS head_pos,
        f.dep,
        s2.string AS dep_string,
        s2.stringextra AS dep_extra,
        s2.pos AS dep_pos,
        f.freq,
        r.freq AS rel_freq,
        hr.freq AS head_rel_freq,
        dr.freq AS dep_rel_freq,
        '{corpus_label}' AS corpus
    FROM `{strings}` AS {term_alias}
    JOIN `{main}` AS f ON {term_alias}.id = f.{join_col}
    JOIN `{strings}` AS {other_alias} ON f.{other_col} = {other_alias}.id
    JOIN `{rel_table}` AS r ON f.rel = r.rel
    JOIN `{head_rel}` AS hr ON f.head = hr.head AND f.rel = hr.rel
    JOIN `{dep_rel}` AS dr ON f.dep = dr.dep AND f.rel = dr.rel
    WHERE
        {term_alias}.string = :term
        {lc}
        {freq_clause}
    """

    sql = f"{_role_select('head')} UNION ALL {_role_select('dep')}"
    return sql, params


def _build_split_triples_query(
    corpus: str,
    *,
    lexeme: bool,
    min_freq: int | None = None,
    start_year: int | None = None,
    end_year: int | None = None,
) -> tuple[str, dict[str, int]]:
    """Build SQL query for relation triples (split tables only).

    Args:
        corpus: The corpus name.
        lexeme: If `True`, select lexemes; if `False`, select word forms.
        min_freq: Minimum frequency filter or `None`.
        start_year: Start year (inclusive) or `None`.
        end_year: End year (inclusive) or `None`.

    Returns:
        A tuple containing the SQL query as a string and a dictionary of parameters.
    """
    tables = _table_names(corpus, split=True)
    lexeme_clause_1 = _lexeme_clause(lexeme)
    lexeme_clause_2 = _lexeme_clause(lexeme, second=True)
    freq_clause = ""
    params: dict[str, int] = {}
    if min_freq is not None:
        freq_clause = " AND f.freq >= :min_freq"
        params["min_freq"] = min_freq
    year_clause, year_params = _year_clause("f.yearfrom", start_year, end_year, prefix="triple")
    params.update(year_params)
    if year_clause:
        year_clause = "AND " + year_clause
    corpus_label = utils.sql_escape(corpus)
    sql = f"""
    WITH target AS (
        SELECT s.id
        FROM `{tables["strings"]}` AS s
        WHERE s.string = :term
    )
    SELECT
        'head' AS role,
        f.id AS relation_id,
        f.yearfrom,
        f.rel,
        f.head,
        hs.string AS head_string,
        hs.stringextra AS head_extra,
        hs.pos AS head_pos,
        f.dep,
        ds.string AS dep_string,
        ds.pos AS dep_pos,
        ds.stringextra AS dep_extra,
        f.freq,
        '{corpus_label}' AS corpus
    FROM `{tables["main"]}` AS f
    JOIN target AS t ON f.head = t.id
    JOIN `{tables["strings"]}` AS hs ON f.head = hs.id
    JOIN `{tables["strings"]}` AS ds ON f.dep = ds.id
    WHERE
    {lexeme_clause_1}
    {year_clause}
    {freq_clause}
    UNION ALL
    SELECT
        'dep' AS role,
        f.id AS relation_id,
        f.yearfrom,
        f.rel,
        f.head,
        hs.string AS head_string,
        hs.stringextra AS head_extra,
        hs.pos AS head_pos,
        f.dep,
        ds.string AS dep_string,
        ds.pos AS dep_pos,
        ds.stringextra AS dep_extra,
        f.freq,
        '{corpus_label}' AS corpus
    FROM `{tables["main"]}` AS f
    JOIN target AS t ON f.dep = t.id
    JOIN `{tables["strings"]}` AS hs ON f.head = hs.id
    JOIN `{tables["strings"]}` AS ds ON f.dep = ds.id
    WHERE
    {lexeme_clause_2}
    {year_clause}
    {freq_clause}
    ORDER BY yearfrom, role, freq DESC
    """
    return sql, params


def _build_head_or_dep_query(
    corpus: str,
    *,
    role: Literal["head", "dep"],
    lexeme: bool,
    start_year: int | None = None,
    end_year: int | None = None,
) -> tuple[str, dict[str, int]]:
    """Build SQL query for head or dep relations (split tables only).

    Args:
        corpus: The corpus name.
        role: Whether to build a query for "head" or "dep" relations.
        lexeme: If `True`, select lexemes; if `False`, select word forms.
        start_year: Start year (inclusive) or `None`.
        end_year: End year (inclusive) or `None`.

    Returns:
        A tuple containing the SQL query as a string and a dictionary of parameters.
    """
    tables = _table_names(corpus, split=True)
    lexeme_clause_1 = _lexeme_clause(lexeme)
    lexeme_clause_2 = _lexeme_clause(lexeme, second=True)
    scope_clause, scope_params = _year_clause("f.yearfrom", start_year, end_year, prefix="scope")
    if scope_clause:
        scope_clause = "AND " + scope_clause

    # Role-specific aliases and table/column names
    alias = "hr" if role == "head" else "dr"
    col = role  # "head" or "dep"
    str_alias = "hs" if role == "head" else "ds"
    freq_alias = f"{col}_rel_freq"
    rel_table_key = f"{col}_rel"

    year_clause, year_params = _year_clause(f"{alias}.yearfrom", start_year, end_year, prefix=role)
    sql = f"""
    WITH target AS (
        SELECT s.id
        FROM `{tables["strings"]}` AS s
        WHERE s.string = :term
    ),
    {col}_scope AS (
        SELECT DISTINCT f.{col}, f.rel
        FROM `{tables["main"]}` AS f
        JOIN target AS t ON f.head = t.id
        WHERE
        {lexeme_clause_1}
        {scope_clause}
        UNION
        SELECT DISTINCT f.{col}, f.rel
        FROM `{tables["main"]}` AS f
        JOIN target AS t ON f.dep = t.id
        WHERE
        {lexeme_clause_2}
        {scope_clause}
    )
    SELECT
        {alias}.{col},
        {str_alias}.string AS {col}_string,
        {str_alias}.stringextra AS {col}_extra,
        {str_alias}.pos AS {col}_pos,
        {alias}.rel,
        {alias}.yearfrom,
        {alias}.freq AS {freq_alias},
        rr.freq AS rel_freq
    FROM {col}_scope AS sco
    JOIN `{tables[rel_table_key]}` AS {alias}
    ON {alias}.{col} = sco.{col} AND {alias}.rel = sco.rel
    JOIN `{tables["rel"]}` AS rr
    ON rr.rel = {alias}.rel AND rr.yearfrom <=> {alias}.yearfrom
    JOIN `{tables["strings"]}` AS {str_alias}
    ON {alias}.{col} = {str_alias}.id
    {"WHERE " + year_clause if year_clause else ""}
    ORDER BY {alias}.{col}, {alias}.rel, {alias}.yearfrom
    """
    params: dict[str, int] = {}
    params.update(scope_params)
    params.update(year_params)
    return sql, params


def _build_rel_query(
    corpus: str,
    *,
    start_year: int | None = None,
    end_year: int | None = None,
) -> tuple[str, dict[str, int]]:
    """Build SQL query for relation frequencies in split tables.

    Args:
        corpus: The corpus name.
        start_year: Start year (inclusive) or `None`.
        end_year: End year (inclusive) or `None`.

    Returns:
        A tuple containing the SQL query as a string and a dictionary of parameters.
    """
    tables = _table_names(corpus, split=True)
    year_clause, year_params = _year_clause("yearfrom", start_year, end_year, prefix="rel")
    sql = f"""
    SELECT rel, yearfrom, freq AS rel_freq
    FROM `{tables["rel"]}`
    {"WHERE " + year_clause if year_clause else ""}
    ORDER BY rel, yearfrom
    """
    return sql, year_params


def _compute_period_bounds(
    span_length: int,
    start_year: int | None,
    end_year: int | None,
    available_years: list[int],
    *,
    align: PeriodAlign = PeriodAlign.newest,
) -> tuple[int, int, int]:
    """Compute the period bounds for the query.

    Args:
        span_length: The length of the span in years.
        start_year: The requested start year or `None`.
        end_year: The requested end year or `None`.
        available_years: List of years for which data is available.
        align: Whether to anchor periods to the oldest or newest year.

    Returns:
        A tuple containing the computed (min_year, max_year, period_origin).

    Raises:
        ValueError: If no data is available or if the parameters are invalid.
    """
    if not available_years:
        raise ValueError("No data returned for the requested period.")
    min_year = start_year if start_year is not None else min(available_years)
    max_year = end_year if end_year is not None else max(available_years)
    if span_length < 1:
        raise ValueError("span_length must be at least 1.")
    if min_year > max_year:
        raise ValueError("start_year is greater than end_year.")
    period_origin = min_year if align is PeriodAlign.oldest else max_year - span_length + 1
    return min_year, max_year, period_origin


def _build_overall_only_relations(
    corpora: list[str],
    corpus_results: dict[str, Any],
    *,
    sort_field: str,
    max_results: int | None,
    corpus_size: int,
    measures: Container[DependencyRelationMeasure],
) -> list[dict[str, str | int | float]]:
    """Build aggregated relation statistics for overall (non-split) data, based on the results from multiple corpora.

    Args:
        corpora: List of corpus names.
        corpus_results: Dictionary of corpus data.
        sort_field: The field to sort by.
        max_results: Maximum number of results per relation and direction.
        corpus_size: Total size of the corpora for relative frequency calculation.
        measures: Set of measures to include in the output.

    Returns:
        List of overall relation statistics.
    """
    relation_buckets: dict[RelationKey, dict[str, Any]] = {}

    # Aggregate data across corpora
    for corpus in corpora:
        data = corpus_results.get(corpus)
        if not data:
            continue

        triples: list[dict[str, Any]] = data.get("triples", [])
        head_rel_map: Counter[tuple[int, str, str]] = data.get("head_rel_map", Counter())
        dep_rel_map: Counter[tuple[int, str, str, str]] = data.get("dep_rel_map", Counter())
        rel_map: Counter[str] = data.get("rel_map", Counter())

        for row in triples:
            head_id = row["head"]
            head_pos = row["head_pos"]
            dep_id = row["dep"]
            dep_pos = row["dep_pos"]
            dep_extra = row["dep_extra"]
            rel = row["rel"]
            freq = row["freq"]
            if freq <= 0:
                continue

            head_rel_freq = row.get("head_rel_freq", head_rel_map.get((head_id, head_pos, rel), 0))
            dep_rel_freq = row.get("dep_rel_freq", dep_rel_map.get((dep_id, dep_pos, dep_extra, rel), 0))
            rel_freq = row.get("rel_freq", rel_map.get(rel, 0))

            aggregate_key: RelationKey = (
                row["role"],
                row["head_string"],
                head_pos,
                rel,
                row["dep_string"],
                dep_pos,
                dep_extra,
            )
            bucket = relation_buckets.setdefault(
                aggregate_key,
                {
                    "role": row["role"],
                    "relation": rel,
                    "head": row["head_string"],
                    "head_pos": head_pos,
                    "dependent": row["dep_string"],
                    "dependent_pos": dep_pos,
                    "dependent_extra": dep_extra,
                    "freq": 0,
                    "head_rel_freq": 0,
                    "dep_rel_freq": 0,
                    "rel_freq": 0,
                    "sources": set(),
                },
            )
            bucket["freq"] += freq
            bucket["head_rel_freq"] += head_rel_freq
            bucket["dep_rel_freq"] += dep_rel_freq
            bucket["rel_freq"] += rel_freq
            rel_id = row.get("relation_id")
            if rel_id is None:
                continue
            bucket["sources"].add(f"{corpus}:{rel_id}")

    if not relation_buckets:
        return []

    relation_entries: list[_OverallRelationEntry] = []

    # Compute MI and build entries
    for key, bucket in relation_buckets.items():
        freq = bucket["freq"]
        head_rel_freq = bucket["head_rel_freq"]
        dep_rel_freq = bucket["dep_rel_freq"]
        rel_freq = bucket["rel_freq"]
        mi_value = _calc_mi(freq, head_rel_freq, dep_rel_freq, rel_freq)
        relation_entries.append(
            {
                "key": key,
                "role": bucket["role"],
                "relation": bucket["relation"],
                "head": bucket["head"],
                "head_pos": bucket["head_pos"],
                "dependent": bucket["dependent"],
                "dependent_pos": bucket["dependent_pos"],
                "dependent_extra": bucket["dependent_extra"],
                "freq": freq,
                "freq_relative": _calc_freq_relative(freq, corpus_size),
                "mi": mi_value,
                "rmi": _calc_rmi(mi_value, rel_freq),
                "sources": sorted(bucket["sources"]),
            }
        )

    # Include tie-break fields here for reproducible sorting
    relation_entries.sort(
        key=lambda entry: (entry["relation"], entry.get(sort_field, entry["mi"]), entry["role"], entry["key"]),
        reverse=True,
    )
    counters: Counter[tuple[str, str]] = Counter()
    selected_entries = []
    for entry in relation_entries:
        relation_name = entry["relation"]
        key = (relation_name, entry["role"])
        counters[key] += 1
        if max_results is not None and counters[key] > max_results:
            continue
        selected_entries.append(entry)

    return [_relation_output(entry, measures) for entry in selected_entries]


class _DependencyRelationsAccumulator:
    """Accumulator for dependency relations relation data across corpora.

    This is only used together with the split (per-year) data.
    """

    def __init__(self) -> None:
        self.triple_strings: dict[RelationKey, dict[str, str]] = {}
        self.triple_freqs: dict[tuple[RelationKey, int | None], int] = defaultdict(int)
        self.head_rel_map: dict[tuple[str, str, str, int | None], int] = defaultdict(int)
        self.dep_rel_map: dict[tuple[str, str, str, str, int | None], int] = defaultdict(int)
        self.rel_year_map: dict[tuple[str, int | None], int] = defaultdict(int)
        self.years_by_rel: dict[str, set[int | None]] = defaultdict(set)
        self.sources: dict[RelationKey, set[str]] = defaultdict(set)
        self.sources_year: dict[tuple[RelationKey, int | None], set[str]] = defaultdict(set)

    def add_corpus_rows(self, corpus: str, data: dict[str, list[dict]]) -> None:
        """Add rows from a corpus to the accumulator."""
        triples = data.get("triples", [])
        for row in triples:
            year = row["yearfrom"]
            role = row["role"]
            head = row["head_string"]
            head_pos = row["head_pos"]
            dep = row["dep_string"]
            dep_pos = row["dep_pos"]
            dep_extra = row["dep_extra"]
            rel = row["rel"]
            freq = row["freq"]
            key: RelationKey = (role, head, head_pos, rel, dep, dep_pos, dep_extra)
            if key not in self.triple_strings:
                self.triple_strings[key] = {
                    "head_string": head,
                    "dep_string": dep,
                }
            self.triple_freqs[key, year] += freq
            self.years_by_rel[rel].add(year)
            relation_id = row["relation_id"]
            source_id = f"{corpus}:{relation_id}"
            self.sources[key].add(source_id)
            self.sources_year[key, year].add(source_id)

        heads = data.get("heads", [])
        for row in heads:
            year = row["yearfrom"]
            head = row["head_string"]
            head_pos = row["head_pos"]
            rel = row["rel"]
            freq = row["head_rel_freq"]
            self.head_rel_map[head, head_pos, rel, year] += freq

        deps = data.get("deps", [])
        for row in deps:
            year = row["yearfrom"]
            dep = row["dep_string"]
            dep_pos = row["dep_pos"]
            dep_extra = row["dep_extra"]
            rel = row["rel"]
            freq = row["dep_rel_freq"]
            self.dep_rel_map[dep, dep_pos, dep_extra, rel, year] += freq

        rels = data.get("rels", [])
        for row in rels:
            year = row["yearfrom"]
            rel = row["rel"]
            freq = row["rel_freq"]
            self.rel_year_map[rel, year] += freq
            self.years_by_rel[rel].add(year)

    def _get_year_range(self) -> tuple[list[int], bool]:
        """Get the range of years from accumulated data.

        Returns:
            Tuple of (sorted list of dated years, whether undated data exists).
        """
        years_set = {year for rel_years in self.years_by_rel.values() for year in rel_years}
        has_undated = None in years_set
        dated_years = sorted(year for year in years_set if year is not None)
        return dated_years, has_undated

    def _get_years_for_relation(self, rel: str) -> Sequence[int | None]:
        """Get sorted years for a specific relation, with None at the end if present.

        Args:
            rel: The relation name.

        Returns:
            List of years (int or None) for this relation.
        """
        rel_years_raw = self.years_by_rel.get(rel, set())
        rel_years = sorted(year for year in rel_years_raw if year is not None)
        if None in rel_years_raw:
            return [*rel_years, None]
        return rel_years

    def _get_freqs_for_year(self, key: RelationKey, year: int | None) -> tuple[int, int, int, int]:
        """Get frequency values for a specific key and year.

        Args:
            key: The relation key tuple.
            year: The year (or None for undated).

        Returns:
            Tuple of (freq, head_rel_freq, dep_rel_freq, rel_freq).
        """
        _, head, head_pos, rel, dep, dep_pos, dep_extra = key
        freq = self.triple_freqs.get((key, year), 0)
        head_rel_freq = self.head_rel_map.get((head, head_pos, rel, year), 0)
        dep_rel_freq = self.dep_rel_map.get((dep, dep_pos, dep_extra, rel, year), 0)
        rel_freq = self.rel_year_map.get((rel, year), 0)
        return freq, head_rel_freq, dep_rel_freq, rel_freq

    def _build_year_entry(
        self,
        key: RelationKey,
        year: int | None,
        freq: int,
        head_rel_freq: int,
        dep_rel_freq: int,
        rel_freq: int,
        mi_value: float,
        corpus_size_per_year: dict[int | None, int],
    ) -> dict[str, object]:
        """Build a per-year entry dictionary.

        Args:
            key: The relation key tuple.
            year: The year.
            freq: The frequency.
            head_rel_freq: Head-relation frequency.
            dep_rel_freq: Dep-relation frequency.
            rel_freq: Relation frequency.
            mi_value: The MI value.
            corpus_size_per_year: Mapping of year to corpus size.

        Returns:
            Dictionary with year entry data.
        """
        year_corpus_size = corpus_size_per_year.get(year, 0)
        return {
            "period_start": year,
            "period_end": year,
            "freq": freq,
            "freq_relative": _calc_freq_relative(freq, year_corpus_size),
            "head_rel_freq": head_rel_freq,
            "dep_rel_freq": dep_rel_freq,
            "rel_freq": rel_freq,
            "mi": mi_value,
            "rmi": _calc_rmi(mi_value, rel_freq),
            "sources": sorted(self.sources_year.get((key, year), set())),
        }

    def _accumulate_period(
        self,
        period_accumulator: dict[tuple[RelationKey, int | None], _PeriodBucket],
        key: RelationKey,
        year: int | None,
        freq: int,
        head_rel_freq: int,
        dep_rel_freq: int,
        rel_freq: int,
        period_origin: int | None,
        period_min: int | None,
        period_max: int | None,
        span_length: int,
        corpus_size_per_year: dict[int | None, int],
    ) -> None:
        """Accumulate data into a period bucket.

        Args:
            period_accumulator: The period accumulator dictionary.
            key: The relation key tuple.
            year: The year.
            freq: The frequency.
            head_rel_freq: Head-relation frequency.
            dep_rel_freq: Dep-relation frequency.
            rel_freq: Relation frequency.
            period_origin: The origin year for period calculation.
            period_min: Minimum period year.
            period_max: Maximum period year.
            span_length: Length of each period.
            corpus_size_per_year: Mapping of year to corpus size.
        """
        if year is None or period_origin is None or period_min is None or period_max is None:
            period_index = None
            period_start = None
            period_end = None
        else:
            period_index = (year - period_origin) // span_length
            period_start = period_origin + period_index * span_length
            period_end = min(period_start + span_length - 1, period_max)
            period_start = max(period_start, period_min)

        bucket_key = (key, period_index)
        bucket: _PeriodBucket | None = period_accumulator.get(bucket_key)
        if bucket is None:
            bucket = {
                "period_start": period_start,
                "period_end": period_end,
                "freq_sum": 0,
                "head_rel_sum": 0,
                "dep_rel_sum": 0,
                "rel_sum": 0,
                "corpus_size_sum": 0,
                "sources": set(),
            }
            period_accumulator[bucket_key] = bucket

        bucket["freq_sum"] += freq
        bucket["head_rel_sum"] += head_rel_freq
        bucket["dep_rel_sum"] += dep_rel_freq
        bucket["rel_sum"] += rel_freq
        bucket["corpus_size_sum"] += corpus_size_per_year.get(year, 0)
        bucket["sources"].update(self.sources_year.get((key, year), set()))

    @staticmethod
    def _finalize_periods(
        period_accumulator: dict[tuple[RelationKey, int | None], _PeriodBucket],
    ) -> dict[RelationKey, list[dict]]:
        """Convert period accumulator to final per-period map.

        Args:
            period_accumulator: The accumulated period data.

        Returns:
            Mapping of relation key to list of period entries.
        """
        per_period_map: dict[RelationKey, list[dict]] = defaultdict(list)
        for (key, _), bucket in period_accumulator.items():
            freq_sum = bucket["freq_sum"]
            if freq_sum == 0:
                continue
            head_sum = bucket["head_rel_sum"]
            dep_sum = bucket["dep_rel_sum"]
            rel_sum = bucket["rel_sum"]
            corpus_size_sum = bucket["corpus_size_sum"]
            mi_value = _calc_mi(freq_sum, head_sum, dep_sum, rel_sum)
            per_period_map[key].append(
                {
                    "period_start": bucket["period_start"],
                    "period_end": bucket["period_end"],
                    "freq": freq_sum,
                    "freq_relative": _calc_freq_relative(freq_sum, corpus_size_sum),
                    "head_rel_freq": head_sum,
                    "dep_rel_freq": dep_sum,
                    "rel_freq": rel_sum,
                    "mi": mi_value,
                    "rmi": _calc_rmi(mi_value, rel_sum),
                    "sources": sorted(bucket["sources"]),
                }
            )
        return per_period_map

    @staticmethod
    def _finalize_overall(overall_accumulator: dict[RelationKey, dict]) -> dict[RelationKey, dict]:
        """Convert overall accumulator to final overall map.

        Args:
            overall_accumulator: The accumulated overall data.

        Returns:
            Mapping of relation key to overall statistics.
        """
        overall_map: dict[RelationKey, dict] = {}
        for key, bucket in overall_accumulator.items():
            freq_sum = bucket["freq_sum"]
            if freq_sum == 0:
                continue
            head_sum = bucket["head_rel_sum"]
            dep_sum = bucket["dep_rel_sum"]
            rel_sum = bucket["rel_sum"]
            mi_value = _calc_mi(freq_sum, head_sum, dep_sum, rel_sum)
            overall_map[key] = {
                "freq": freq_sum,
                "head_rel_freq": head_sum,
                "dep_rel_freq": dep_sum,
                "rel_freq": rel_sum,
                "mi": mi_value,
            }
        return overall_map

    def build(
        self,
        span_length: int,
        include_years: bool,
        include_periods: bool,
        corpus_size_per_year: dict[int | None, int],
        *,
        start_year: int | None = None,
        end_year: int | None = None,
        period_align: PeriodAlign = PeriodAlign.newest,
        compute_overall: bool = True,
    ) -> tuple[
        dict[RelationKey, dict],
        dict[RelationKey, list[dict]],
        dict[RelationKey, list[dict]],
        tuple[int, int] | None,
    ]:
        """Build the final relation maps from accumulated data.

        Args:
            span_length: The period span length in years.
            include_years: Whether to include per-year data.
            include_periods: Whether to include per-period data.
            corpus_size_per_year: Mapping of year to corpus size.
            start_year: Optional start year filter.
            end_year: Optional end year filter.
            period_align: Alignment for periods ("oldest" or "newest").
            compute_overall: Whether to compute overall statistics.

        Returns:
            Tuple of (overall_map, per_year_map, per_period_map, bounds).
        """
        if not self.triple_strings:
            return {}, {}, {}, None

        dated_years, has_undated = self._get_year_range()
        if not dated_years and not has_undated:
            return {}, {}, {}, None

        # Compute period bounds
        period_min: int | None = None
        period_max: int | None = None
        period_origin: int | None = None
        if dated_years:
            period_min, period_max, period_origin = _compute_period_bounds(
                span_length, start_year, end_year, dated_years, align=period_align
            )

        # Initialize accumulators
        per_year_map: dict[RelationKey, list[dict]] = defaultdict(list) if include_years else {}
        period_accumulator: dict[tuple[RelationKey, int | None], _PeriodBucket] = {}
        overall_accumulator: dict[RelationKey, dict] = {}
        rel_years_map = {rel: self._get_years_for_relation(rel) for rel in self.years_by_rel}

        # Process each triple
        for key in self.triple_strings:
            rel = key[3]
            for year in rel_years_map.get(rel, []):
                freq, head_rel_freq, dep_rel_freq, rel_freq = self._get_freqs_for_year(key, year)

                # This check is probably not necessary
                if freq == 0 and head_rel_freq == 0 and dep_rel_freq == 0 and rel_freq == 0:
                    continue

                mi_value = _calc_mi(freq, head_rel_freq, dep_rel_freq, rel_freq)

                # Per-year accumulation
                if include_years and freq > 0:
                    per_year_map[key].append(
                        self._build_year_entry(
                            key, year, freq, head_rel_freq, dep_rel_freq, rel_freq, mi_value, corpus_size_per_year
                        )
                    )

                # Period accumulation
                if include_periods:
                    self._accumulate_period(
                        period_accumulator,
                        key,
                        year,
                        freq,
                        head_rel_freq,
                        dep_rel_freq,
                        rel_freq,
                        period_origin,
                        period_min,
                        period_max,
                        span_length,
                        corpus_size_per_year,
                    )

                # Overall accumulation
                if compute_overall:
                    bucket = overall_accumulator.setdefault(
                        key, {"freq_sum": 0, "head_rel_sum": 0, "dep_rel_sum": 0, "rel_sum": 0}
                    )
                    bucket["freq_sum"] += freq
                    bucket["head_rel_sum"] += head_rel_freq
                    bucket["dep_rel_sum"] += dep_rel_freq
                    bucket["rel_sum"] += rel_freq

        # Finalize results
        per_period_map = self._finalize_periods(period_accumulator) if include_periods else {}
        overall_map = self._finalize_overall(overall_accumulator) if compute_overall else {}
        bounds = (period_min, period_max) if period_min is not None and period_max is not None else None

        return overall_map, per_year_map, per_period_map, bounds


async def _fetch_mappings(
    conn: AsyncConnection,
    sql: str,
    params: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Execute SQL and return mapping rows as plain dictionaries."""  # ruff: ignore[docstring-missing-returns]
    result = await conn.execute(text(sql), params or {})
    return [dict(row) for row in result.mappings().all()]


async def _fetch_split_relation_rows(
    conn: AsyncConnection,
    corpus: str,
    term: str,
    is_lexeme: bool,
    min_freq: int | None,
    start_year: int | None = None,
    end_year: int | None = None,
) -> dict:
    """Fetch split (yearly) relation rows for a specific corpus.

    Args:
        conn: Async SQLAlchemy connection.
        corpus: The corpus name.
        term: The target term.
        is_lexeme: If `True`, select lexemes; if `False`, select word forms.
        min_freq: Minimum frequency filter or `None`.
        start_year: Start year (inclusive) or `None`.
        end_year: End year (inclusive) or `None`.

    Returns:
        A dictionary containing lists of relation rows.
    """
    triple_sql, triple_params = _build_split_triples_query(
        corpus,
        lexeme=is_lexeme,
        min_freq=min_freq,
        start_year=start_year,
        end_year=end_year,
    )
    head_sql, head_params = _build_head_or_dep_query(
        corpus, role="head", lexeme=is_lexeme, start_year=start_year, end_year=end_year
    )
    dep_sql, dep_params = _build_head_or_dep_query(
        corpus, role="dep", lexeme=is_lexeme, start_year=start_year, end_year=end_year
    )
    rel_sql, rel_params = _build_rel_query(corpus, start_year=start_year, end_year=end_year)

    triples, heads, deps, rels = await asyncio.gather(
        _fetch_mappings(conn, triple_sql, {"term": term, **triple_params}),
        _fetch_mappings(conn, head_sql, {"term": term, **head_params}),
        _fetch_mappings(conn, dep_sql, {"term": term, **dep_params}),
        _fetch_mappings(conn, rel_sql, rel_params),
    )

    return {
        "triples": triples,
        "heads": heads,
        "deps": deps,
        "rels": rels,
    }


async def _fetch_overall_relation_rows(
    conn: AsyncConnection,
    corpus: str,
    term: str,
    is_lexeme: bool,
    min_freq: int | None,
) -> dict[str, object]:
    """Fetch combined overall relation rows using query optimized for overall data.

    Args:
        conn: Async SQLAlchemy connection.
        corpus: The corpus name.
        term: The target term.
        is_lexeme: If `True`, select lexemes; if `False`, select word forms.
        min_freq: Minimum frequency filter or `None`.

    Returns:
        A dictionary containing relation rows and frequency maps.
    """
    sql, params = _build_overall_triples_query(corpus, lexeme=is_lexeme, min_freq=min_freq)
    triples = await _fetch_mappings(conn, sql, {"term": term, **params})

    # Maps for deduplicating head/dep/rel frequencies across rows
    head_rel_map: Counter[tuple[int, str, str]] = Counter()
    dep_rel_map: Counter[tuple[int, str, str, str]] = Counter()
    rel_map: Counter[str] = Counter()

    for row in triples:
        head_rel_map[row["head"], row["head_pos"], row["rel"]] = row["head_rel_freq"]
        dep_rel_map[row["dep"], row["dep_pos"], row["dep_extra"], row["rel"]] = row["dep_rel_freq"]
        rel_map[row["rel"]] = row["rel_freq"]

    return {
        "triples": triples,
        "head_rel_map": head_rel_map,
        "dep_rel_map": dep_rel_map,
        "rel_map": rel_map,
    }


def _build_time_rows(
    acc: "_DependencyRelationsAccumulator",
    data_map: dict,
    keys: list[tuple] | None = None,
) -> list[dict[str, object]]:
    """Build per-year or per-period relation rows.

    Args:
        acc: The dependency relations accumulator.
        data_map: Mapping of keys to time-based data.
        keys: Optional list of keys to include.

    Returns:
        List of time-based relation rows.
    """
    rows: list[dict[str, object]] = []
    items = ((key, data_map.get(key, [])) for key in keys) if keys is not None else data_map.items()
    for key, entries in items:
        if not entries:
            continue
        strings = acc.triple_strings.get(key)
        if not strings:
            continue
        role, _, head_pos, rel, _, dep_pos, dep_extra = key
        rows.extend(
            {
                "role": role,
                "head": strings["head_string"],
                "head_pos": head_pos,
                "relation": rel,
                "dependent": strings["dep_string"],
                "dependent_pos": dep_pos,
                "dependent_extra": dep_extra,
                "period_start": row["period_start"],
                "period_end": row["period_end"],
                "freq": row["freq"],
                "freq_relative": row["freq_relative"],
                "head_rel_freq": row["head_rel_freq"],
                "dep_rel_freq": row["dep_rel_freq"],
                "rel_freq": row["rel_freq"],
                "mi": row["mi"],
                "rmi": row["rmi"],
                "sources": row["sources"],
            }
            for row in entries
        )
    return rows


def _build_period_token_totals(
    corpus_size_per_year: Mapping[int | None, int],
    *,
    period_size: int,
    period_align: PeriodAlign,
    start_year: int | None,
    end_year: int | None,
    bounds: tuple[int, int] | None = None,
) -> dict[tuple[int | None, int | None], int]:
    """Aggregate total token frequencies into the same buckets as the relation periods.

    Args:
        corpus_size_per_year: Mapping of year to total token frequency for selected corpora.
        period_size: Period size in years.
        period_align: Alignment mode used for period bucket boundaries.
        start_year: Optional start year filter.
        end_year: Optional end year filter.
        bounds: Optional precomputed period bounds.

    Returns:
        Mapping from period-boundary pairs to token totals.
    """
    if not corpus_size_per_year:
        return {}

    period_min: int | None = None
    period_max: int | None = None
    period_origin: int | None = None

    dated_years = sorted(year for year in corpus_size_per_year if year is not None)
    if dated_years:
        if bounds is not None:
            period_min, period_max = bounds
            period_origin = period_min if period_align is PeriodAlign.oldest else period_max - period_size + 1
        else:
            period_min, period_max, period_origin = _compute_period_bounds(
                period_size,
                start_year,
                end_year,
                dated_years,
                align=period_align,
            )

    bucket_totals: dict[tuple[int | None, int | None], int] = defaultdict(int)
    for year, freq in corpus_size_per_year.items():
        period_start: int | None
        period_end: int | None

        if (
            year is not None
            and period_min is not None
            and period_max is not None
            and not (period_min <= year <= period_max)
        ):
            continue

        if year is None:
            period_start = None
            period_end = None
        elif period_size == 1:
            period_start = year
            period_end = year
        else:
            assert period_origin is not None
            assert period_min is not None
            assert period_max is not None
            period_index = (year - period_origin) // period_size
            raw_start = period_origin + period_index * period_size
            period_end = min(raw_start + period_size - 1, period_max)
            period_start = max(raw_start, period_min)

        bucket_totals[period_start, period_end] += int(freq)

    sorted_bucket_keys = sorted(
        bucket_totals,
        key=lambda key: (
            1 if key[0] is None else 0,
            key[0] if key[0] is not None else float("inf"),
            key[1] if key[1] is not None else float("inf"),
        ),
    )
    return {key: bucket_totals[key] for key in sorted_bucket_keys}


def _token_totals_by_year(
    corpora: Mapping[str, list[token_distribution.TokenPeriodData]],
) -> dict[int | None, int]:
    """Expand yearly token periods into combined per-year totals.

    Returns:
        Token totals keyed by year, with `None` for undated material.
    """
    totals: dict[int | None, int] = defaultdict(int)
    for periods in corpora.values():
        for period in periods:
            if not period.dated:
                totals[None] += period.tokens
                continue
            assert period.start is not None
            assert period.end is not None
            for year in range(period.start, period.end + 1):
                totals[year] += period.tokens
    return totals


def _serialize_relation_periods(
    token_totals: Mapping[tuple[int | None, int | None], int],
    rows: Iterable[dict[str, object]],
    measures: Container[DependencyRelationMeasure],
) -> list[dict[str, object]]:
    """Combine token totals and relation rows into period records.

    Returns:
        Dated period records followed by an undated record when present.
    """
    periods: dict[tuple[int | None, int | None], dict[str, object]] = {
        bounds: {"tokens": tokens, "relations": []} for bounds, tokens in token_totals.items()
    }
    for row in rows:
        bounds = (cast("int | None", row["period_start"]), cast("int | None", row["period_end"]))
        period = periods.setdefault(bounds, {"tokens": 0, "relations": []})
        relations = period["relations"]
        assert isinstance(relations, list)
        relations.append(_relation_output(row, measures))

    def sort_key(bounds: tuple[int | None, int | None]) -> tuple[int, float, float]:
        return (
            1 if bounds[0] is None else 0,
            float("inf") if bounds[0] is None else bounds[0],
            float("inf") if bounds[1] is None else bounds[1],
        )

    result = []
    for (period_start, period_end), period in sorted(periods.items(), key=lambda item: sort_key(item[0])):
        if period_start is None or period_end is None:
            result.append({"dated": False, **period})
        else:
            result.append(
                {
                    "start": f"{period_start:04d}-01-01",
                    "end": f"{period_end:04d}-12-31",
                    **period,
                }
            )
    return result


def _limit_rows_per_bucket(
    rows: list[dict[str, object]],
    bucket_field: str,
    sort_field: str,
    max_results: int | None,
) -> list[dict[str, object]]:
    """Apply per-bucket result limiting.

    Args:
        rows: List of relation rows.
        bucket_field: The field to use for bucketing (e.g., "year").
        sort_field: The field to sort by within each bucket (e.g., "freq" or "mi").
        max_results: Maximum number of results per bucket and direction.

    Returns:
        List of limited relation rows.
    """
    if not rows or max_results is None:
        return rows
    buckets: dict[object, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        buckets[row[bucket_field]].append(row)

    limited: list[dict[str, object]] = []

    def sort_value(r: dict[str, object]) -> float:
        val = r.get(sort_field)
        if isinstance(val, (int, float)):
            return float(val)
        backup = r.get("mi")
        return float(backup) if isinstance(backup, (int, float)) else 0.0

    def bucket_sort_key(key: object) -> tuple[int, object]:
        return (1 if key is None else 0, key if key is not None else float("-inf"))

    for bucket_key in sorted(buckets, key=bucket_sort_key):
        bucket_rows = sorted(buckets[bucket_key], key=sort_value, reverse=True)
        counters: Counter[tuple[str, str]] = Counter()
        bucket_limited: list[dict[str, object]] = []
        for row in bucket_rows:
            counter_key = (str(row["relation"]), str(row["role"]))
            counters[counter_key] += 1
            if counters[counter_key] > max_results:
                continue
            bucket_limited.append(row)
        limited.extend(bucket_limited)

    return limited


SourcesParam: TypeAlias = Annotated[
    list[Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_.-]+:\d+$")]],
    Query(
        description="Source ids in the format `CORPUS:ID`.",
        examples=[["romi:253662", "romi:253663"]],
        min_length=1,
    ),
    BeforeValidator(utils.split_csv),
]


async def _existing_tables(conn: AsyncConnection, pattern: str) -> set[str]:
    rows = await _fetch_mappings(conn, "SHOW TABLES LIKE :pattern", {"pattern": pattern})
    return {str(next(iter(row.values()))) for row in rows}


async def _validate_dependency_relations_request(
    ctx: CtxDep,
    corpora: list[str],
    include_split: bool,
    include_overall: bool,
    start_year: int | None,
    end_year: int | None,
) -> None:
    """Validate authorization and cross-field relation options before streaming starts.

    Raises:
        APIValidationError: If no result scope is selected or the year range is invalid.
    """
    await auth.check_authorization(corpora, ctx)
    if not include_split and not include_overall:
        raise APIValidationError("At least one of 'include_split' or 'include_overall' must be true.")
    if start_year is not None and end_year is not None and start_year > end_year:
        raise APIValidationError("'start_year' is greater than 'end_year'.")


async def _dependency_relations_impl(
    ctx: CtxDep,
    corpora: list[str],
    term: str,
    term_type: TermType,
    min_freq: int | None,
    sort_field: DependencyRelationMeasure,
    max_results: int | None,
    include_split: bool,
    period_size: int,
    period_align: PeriodAlign,
    start_year: int | None,
    end_year: int | None,
    include_overall: bool,
    max_scope: MaxScope,
    measures: Container[DependencyRelationMeasure],
    abort_signal: AbortSignal | None = None,
) -> AsyncIterator[ResponseFragment]:
    """Shared implementation for `/dependency-relations` and `/dependency-relations/time`.

    Args:
        ctx: Common dependencies.
        corpora: List of corpus names.
        term: The target term.
        term_type: The type of the target term (lexeme or word form).
        min_freq: Minimum frequency filter or `None`.
        sort_field: The field to sort results by.
        max_results: Maximum number of results per relation and direction.
        include_split: Whether to include split (per-year) data.
        period_size: The size of periods in years for split data.
        period_align: Alignment for periods ("oldest" or "newest").
        start_year: Optional start year filter for split data.
        end_year: Optional end year filter for split data.
        include_overall: Whether to include overall (non-split) data.
        max_scope: How max-result limiting is scoped ("overall" or "per_period").
        measures: Which measures to include in the output.
        abort_signal: Optional signal for aborting long-running operations.

    Yields:
        Progress events followed by a dictionary containing the results.

    Raises:
        APIValidationError: If none of the selected corpora has dependency-relation data.
    """
    is_lexeme = term_type == TermType.lexeme
    limit_per_period = max_scope == MaxScope.per_period
    time_filter = start_year is not None or end_year is not None
    # Use split tables whenever split output or year filtering is requested
    use_split_data = include_split or time_filter
    overall_only = not include_split

    result: dict[str, Any] = {}
    corpus_results: dict[str, dict[str, Any]] = {}
    cache_prefixes: dict[str, str] = {}
    memcached_keys: dict[str, str] = {}
    cache_checksum: str | None = None
    cached_corpora: set[str] = set()

    if ctx.common.cache:
        cache_checksum = utils.get_hash((term, is_lexeme, min_freq, use_split_data, start_year, end_year))
        cache_prefixes = await caching.cache_prefix(ctx.cache, corpora)
        for corpus in corpora:
            cache_key = f"{cache_prefixes[corpus]}:relations_{cache_checksum}"
            memcached_keys[cache_key] = corpus
        cached_data = await ctx.cache.get_many(memcached_keys.keys())
        expected_keys = (
            {"triples", "heads", "deps", "rels"}
            if use_split_data
            else {"triples", "head_rel_map", "dep_rel_map", "rel_map"}
        )
        for key, data in cached_data.items():
            corpus_name = memcached_keys.get(key)
            if not corpus_name or not isinstance(data, dict):
                continue
            if not expected_keys <= data.keys():
                continue
            corpus_results[corpus_name] = data
            cached_corpora.add(corpus_name)

    async with ctx.db.async_connection() as conn:
        await conn.execute(text("SET @@session.long_query_time = 1000;"))
        tables = await _existing_tables(conn, f"{settings.DB_DEPENDENCY_RELATIONS_TABLE_PREFIX}_%_head_rel")
        table_suffix = f"{SPLIT_SUFFIX}_head_rel" if use_split_data else "_head_rel"

        # Filter out corpora which don't exist in database
        corpora = [
            c for c in corpora if f"{settings.DB_DEPENDENCY_RELATIONS_TABLE_PREFIX}_{c.upper()}{table_suffix}" in tables
        ]
        corpora_rest = [c for c in corpora if c not in cached_corpora]

        if not corpora:
            raise APIValidationError("No dependency relations data available for the selected corpora.")

        if corpora_rest and ctx.common.stream:
            yield ProgressEvent(completed=0, total=len(corpora_rest), corpora=list(corpora_rest))

        progress_index = 0

        # Fetch per-corpus rows from the chosen table family
        for corpus in corpora_rest:
            if abort_signal and abort_signal.is_set():
                return
            if use_split_data:
                data = await _fetch_split_relation_rows(
                    conn,
                    corpus,
                    term,
                    is_lexeme,
                    min_freq,
                    start_year=start_year,
                    end_year=end_year,
                )
            else:
                # Neither split output nor year filtering requested: use overall-optimized query
                data = await _fetch_overall_relation_rows(conn, corpus, term, is_lexeme, min_freq)
            corpus_results[corpus] = data
            if ctx.common.cache and cache_checksum is not None:
                cache_key = f"{cache_prefixes[corpus]}:relations_{cache_checksum}"
                try:
                    await ctx.cache.add(cache_key, data)
                except CacheError:
                    pass
            if ctx.common.stream:
                progress_index += 1
                yield ProgressEvent(
                    completed=progress_index,
                    total=len(corpora_rest),
                    corpus=corpus,
                )

    # Fast path: overall-only with no year filtering
    if overall_only and not use_split_data:
        if DependencyRelationMeasure.freq_relative in measures:
            # Avoid calling CWB if relative frequencies are not needed, to be able to test the endpoint without CWB
            corpus_data = await info.get_corpus_info(ctx=ctx, corpora=corpora, no_combined_cache=True)
            total_corpus_size = sum(int(corpus_data["corpora"][corpus]["info"]["size"]) for corpus in corpora)
        else:
            total_corpus_size = 0

        result["relations"] = _build_overall_only_relations(
            corpora,
            corpus_results,
            sort_field=sort_field.value,
            max_results=max_results,
            corpus_size=total_corpus_size,
            measures=measures,
        )
        yield result
        return

    # Everything past this point uses the accumulator for split/overall data

    # Get yearly size of corpora to be able to compute relative frequencies
    corpus_timedata = await token_distribution.get_token_distribution(
        ctx,
        corpora,
        granularity=params.Granularity.year,
        include_combined=False,
        include_per_corpus=True,
        no_combined_cache=True,
    )

    # Sum up total frequencies per year
    assert corpus_timedata.corpora is not None
    corpus_size_per_year = _token_totals_by_year(corpus_timedata.corpora)

    if time_filter:
        filtered_sizes: dict[int | None, int] = {}
        for year, freq in corpus_size_per_year.items():
            if year is None:
                filtered_sizes[year] = freq
                continue
            if start_year is not None and year < start_year:
                continue
            if end_year is not None and year > end_year:
                continue
            filtered_sizes[year] = freq
        corpus_size_per_year = filtered_sizes

    # Total corpus size across (possibly filtered) years
    total_corpus_size = sum(corpus_size_per_year.values())

    # Aggregate split rows for overall + time-sliced outputs
    acc = _DependencyRelationsAccumulator()
    for corpus in corpora:
        if corpus_data := corpus_results.get(corpus):
            acc.add_corpus_rows(corpus, corpus_data)

    include_years = include_split and period_size == 1
    include_periods = include_split and period_size > 1
    compute_overall = include_overall or not limit_per_period  # Overall either requested or needed for scoping
    overall_map, per_year_map, per_period_map, bounds = acc.build(
        period_size,
        include_years,
        include_periods,
        period_align=period_align,
        compute_overall=compute_overall,
        corpus_size_per_year=corpus_size_per_year,
        start_year=start_year,
        end_year=end_year,
    )
    period_token_totals: dict[tuple[int | None, int | None], int] = {}
    if include_split:
        period_token_totals = _build_period_token_totals(
            corpus_size_per_year,
            period_size=period_size,
            period_align=period_align,
            start_year=start_year,
            end_year=end_year,
            bounds=bounds,
        )

    overall_relation_entries: list[_OverallRelationEntry] = []
    if overall_map:
        for key, bucket in overall_map.items():
            strings = acc.triple_strings.get(key)
            if not strings:
                continue
            role, _, head_pos, rel, _, dep_pos, dep_extra = key
            overall_relation_entries.append(
                {
                    "role": role,
                    "key": key,
                    "relation": rel,
                    "head": strings["head_string"],
                    "head_pos": head_pos,
                    "dependent": strings["dep_string"],
                    "dependent_pos": dep_pos,
                    "dependent_extra": dep_extra,
                    "freq": int(bucket["freq"]),
                    "freq_relative": _calc_freq_relative(int(bucket["freq"]), total_corpus_size),
                    "mi": bucket["mi"],
                    "rmi": _calc_rmi(bucket["mi"], bucket["rel_freq"]),
                    "sources": sorted(acc.sources.get(key, [])),
                }
            )

    selected_entries: list[_OverallRelationEntry] = []
    selected_keys: list[RelationKey] = []

    if overall_relation_entries:
        # We have overall entries, meaning either overall results were requested or they are needed for scoping
        # time-sliced results.

        # Sort overall entries by relation and the chosen sort field, then apply max_results per relation and role.
        overall_relation_entries.sort(
            key=lambda entry: (entry["relation"], entry.get(sort_field.value, entry["mi"])), reverse=True
        )
        counters: Counter[tuple[str, str]] = Counter()
        for entry in overall_relation_entries:
            key = (entry["relation"], entry["role"])
            counters[key] += 1
            if max_results is not None and counters[key] > max_results:
                continue
            selected_entries.append(entry)
        if include_overall:
            result["relations"] = [_relation_output(entry, measures) for entry in selected_entries]
        if not limit_per_period:
            # max_scope=overall: time results must be scoped to selected overall relations
            selected_keys = [entry["key"] for entry in selected_entries]
    elif include_overall:
        result["relations"] = []

    # Build per-year/per-period outputs when requested
    if include_split:
        per_period_rows: list[dict[str, object]] = []
        if include_years:
            per_period_rows.extend(_build_time_rows(acc, per_year_map, None if limit_per_period else selected_keys))
        if include_periods:
            per_period_rows.extend(_build_time_rows(acc, per_period_map, None if limit_per_period else selected_keys))

        if limit_per_period and max_results is not None:
            per_period_rows = _limit_rows_per_bucket(per_period_rows, "period_start", sort_field.value, max_results)
        per_period_rows.sort(
            key=lambda row: (
                row["relation"],
                row["head"],
                row["dependent"],
                1 if row["period_start"] is None else 0,
                row["period_start"],
            )
        )
        if bounds is not None:
            result["range"] = {"start": bounds[0], "end": bounds[1]}
        result["period_size"] = period_size
        result["periods"] = _serialize_relation_periods(period_token_totals, per_period_rows, measures)

    yield result


class DependencyRelationsRequest(RequestModel):
    """Request for dependency relation statistics."""

    json_array_fields = frozenset({"corpora", "measures"})

    corpora: params.CorporaParam
    term: TermParam
    term_type: TermTypeParam = TermType.word
    min_freq: MinFreqParam = None
    max_results: MaxResultsParam = 15
    sort: RelationsSortParam = DependencyRelationMeasure.mi
    include_time: RelationsIncludeTimeParam = False
    period_size: PeriodSizeParam = 1
    period_align: PeriodAlignParam = PeriodAlign.newest
    start_year: YearParam = None
    end_year: YearParam = None
    include_overall: IncludeOverallParam = True
    max_scope: MaxScopeParam = MaxScope.per_period
    measures: MeasuresParam = tuple(DependencyRelationMeasure)


class DependencyRelationsTimeRequest(RequestModel):
    """Request for dependency relation statistics over time."""

    json_array_fields = frozenset({"corpora", "measures"})

    corpora: params.CorporaParam
    term: TermParam
    term_type: TermTypeParam = TermType.word
    min_freq: MinFreqParam = None
    max_results: MaxResultsParam = 15
    sort: RelationsSortParam = DependencyRelationMeasure.mi
    period_size: PeriodSizeParam = 1
    period_align: PeriodAlignParam = PeriodAlign.newest
    start_year: YearParam = None
    end_year: YearParam = None
    include_overall: IncludeOverallParam = False
    max_scope: MaxScopeParam = MaxScope.per_period
    measures: MeasuresParam = tuple(DependencyRelationMeasure)


class DependencyRelationsQuery(QueryRequestModel, DependencyRelationsRequest):
    """GET query for dependency relation statistics."""

    csv_fields = DependencyRelationsRequest.json_array_fields


class DependencyRelationsTimeQuery(QueryRequestModel, DependencyRelationsTimeRequest):
    """GET query for dependency relation statistics over time."""

    csv_fields = DependencyRelationsTimeRequest.json_array_fields


@router.get(
    "/dependency-relations",
    response_model=None,
    responses=docs_response(RelationsResponse, corpus_authorization=True, cqp_error=True),
    summary="Dependency Relations",
    description=DEPENDENCY_RELATIONS_DESCRIPTION,
    operation_id="get_dependency_relations",
)
@api_handler
async def relations_get(
    ctx: QueryCtxDep,
    query: Annotated[DependencyRelationsQuery, Query()],
    abort_signal: AbortDep = None,
) -> AsyncIterator[ResponseFragment]:
    """Calculate dependency relations with the given query parameters.

    Returns:
        The dependency-relation result stream.
    """
    return await _relations(ctx, query.to_request(DependencyRelationsRequest), abort_signal)


@router.post(
    "/dependency-relations",
    response_model=None,
    responses=docs_response(RelationsResponse, corpus_authorization=True, cqp_error=True),
    summary="Dependency Relations",
    description=DEPENDENCY_RELATIONS_DESCRIPTION,
    operation_id="post_dependency_relations",
)
@api_handler
async def relations_post(
    ctx: CtxDep, request: DependencyRelationsRequest, abort_signal: AbortDep = None
) -> AsyncIterator[ResponseFragment]:
    """Calculate dependency relations with the given parameters.

    Returns:
        The dependency-relation result stream.
    """
    return await _relations(ctx, request, abort_signal)


async def _relations(
    ctx: CtxDep, request: DependencyRelationsRequest, abort_signal: AbortSignal | None
) -> AsyncIterator[ResponseFragment]:
    """Calculate dependency relations data.

    Returns:
        An async iterator yielding dependency relation data.
    """
    await _validate_dependency_relations_request(
        ctx=ctx,
        corpora=request.corpora,
        include_split=request.include_time,
        include_overall=request.include_overall,
        start_year=request.start_year,
        end_year=request.end_year,
    )
    return _dependency_relations_impl(
        ctx=ctx,
        corpora=request.corpora,
        term=request.term,
        term_type=request.term_type,
        min_freq=request.min_freq,
        sort_field=request.sort,
        max_results=request.max_results or None,
        include_split=request.include_time,
        period_size=request.period_size,
        period_align=request.period_align,
        start_year=request.start_year,
        end_year=request.end_year,
        include_overall=request.include_overall,
        max_scope=request.max_scope,
        measures=request.measures,
        abort_signal=abort_signal,
    )


@router.get(
    "/dependency-relations/time",
    response_model=None,
    responses=docs_response(RelationsResponse, corpus_authorization=True, cqp_error=True),
    summary="Dependency Relations Over Time",
    description=DEPENDENCY_RELATIONS_TIME_DESCRIPTION,
    operation_id="get_dependency_relations_time",
)
@api_handler
async def relations_time_get(
    ctx: QueryCtxDep,
    query: Annotated[DependencyRelationsTimeQuery, Query()],
    abort_signal: AbortDep = None,
) -> AsyncIterator[ResponseFragment]:
    """Calculate time-split dependency relations with the given query parameters.

    Returns:
        The dependency-relation result stream.
    """
    return await _relations_time(ctx, query.to_request(DependencyRelationsTimeRequest), abort_signal)


@router.post(
    "/dependency-relations/time",
    response_model=None,
    responses=docs_response(RelationsResponse, corpus_authorization=True, cqp_error=True),
    summary="Dependency Relations Over Time",
    description=DEPENDENCY_RELATIONS_TIME_DESCRIPTION,
    operation_id="post_dependency_relations_time",
)
@api_handler
async def relations_time_post(
    ctx: CtxDep, request: DependencyRelationsTimeRequest, abort_signal: AbortDep = None
) -> AsyncIterator[ResponseFragment]:
    """Calculate time-split dependency relations with the given parameters.

    Returns:
        The dependency-relation result stream.
    """
    return await _relations_time(ctx, request, abort_signal)


async def _relations_time(
    ctx: CtxDep, request: DependencyRelationsTimeRequest, abort_signal: AbortSignal | None
) -> AsyncIterator[ResponseFragment]:
    """Calculate dependency relations data with time splits.

    Returns:
        An async iterator yielding dependency relation data with time splits.
    """
    await _validate_dependency_relations_request(
        ctx=ctx,
        corpora=request.corpora,
        include_split=True,
        include_overall=request.include_overall,
        start_year=request.start_year,
        end_year=request.end_year,
    )
    return _dependency_relations_impl(
        ctx=ctx,
        corpora=request.corpora,
        term=request.term,
        term_type=request.term_type,
        min_freq=request.min_freq,
        sort_field=request.sort,
        max_results=request.max_results or None,
        include_split=True,
        period_size=request.period_size,
        period_align=request.period_align,
        start_year=request.start_year,
        end_year=request.end_year,
        include_overall=request.include_overall,
        max_scope=request.max_scope,
        measures=request.measures,
        abort_signal=abort_signal,
    )


def _parse_sources(sources: list[str]) -> dict[str, set[int]]:
    parsed: dict[str, set[int]] = defaultdict(set)
    for item in sources:
        try:
            corpus, relation_id = item.split(":", 1)
            parsed[utils.normalize_corpus_id(corpus)].add(int(relation_id))
        except ValueError as exc:
            raise APIValidationError("Malformed value for key 'sources'. Expected 'CORPUS:ID'.") from exc
    return parsed


@dataclass(frozen=True, slots=True)
class _RelationSentenceRequestState:
    """Validated state shared by a relation-sentence route and its stream."""

    source_map: dict[str, set[int]]
    concordance_params: concordance.ConcordanceParameters


async def _prepare_relation_sentence_request(
    ctx: CtxDep,
    sources: list[str],
    limit: int,
    attributes: Sequence[str],
    struct_attributes: Sequence[str],
    default_context: str | None,
) -> _RelationSentenceRequestState:
    """Parse, authorize, and validate relation-sentence parameters before streaming.

    Returns:
        Parsed relation sources and a concordance parameter template.
    """
    source_map = _parse_sources(sources)
    await auth.check_authorization(source_map, ctx)
    concordance_params = concordance.parse_parameters(
        corpora=list(source_map),
        cqp_query=["[]"],
        offset=0,
        limit=limit,
        attributes=attributes or ["word"],
        struct_attributes=["sentence_id", *set(struct_attributes)],
        default_context=default_context,
    )
    return _RelationSentenceRequestState(source_map=source_map, concordance_params=concordance_params)


async def _relations_sentences_impl(
    ctx: CtxDep,
    request_state: _RelationSentenceRequestState,
    offset: int,
    limit: int,
    yearly: bool,
    abort_signal: AbortSignal | None = None,
) -> dict[str, Any]:
    source_map = request_state.source_map
    table_suffix = f"{SPLIT_SUFFIX}_sentences" if yearly else "_sentences"
    debug: dict[str, Any] = {}
    result: dict[str, Any] = {"total_hits": 0, "hits_by_corpus": {}, "corpus_order": [], "kwic": []}

    sql_query_start_time = time.perf_counter()
    async with ctx.db.async_connection() as conn:
        await conn.execute(text("SET @@session.long_query_time = 1000;"))
        tables = await _existing_tables(conn, f"{settings.DB_DEPENDENCY_RELATIONS_TABLE_PREFIX}_%{table_suffix}")
        filtered_source = sorted(
            [
                (corpus, ids)
                for corpus, ids in source_map.items()
                if f"{settings.DB_DEPENDENCY_RELATIONS_TABLE_PREFIX}_{corpus.upper()}{table_suffix}" in tables
            ]
        )
        if not filtered_source:
            if ctx.common.debug:
                result["debug"] = {"sql_time": time.perf_counter() - sql_query_start_time}
            return result
        corpora = [corpus for corpus, _ in filtered_source]

        selects: list[str] = []
        counts: list[str] = []
        for corpus, ids in filtered_source:
            ids_list = "(" + ", ".join(f"{i:d}" for i in sorted(ids)) + ")"
            corpus_table_sentences = f"{settings.DB_DEPENDENCY_RELATIONS_TABLE_PREFIX}_{corpus.upper()}{table_suffix}"
            selects.append(
                f"""(
                    SELECT
                        S.sentence,
                        S.start,
                        S.end,
                        '{utils.sql_escape(corpus)}' AS corpus
                    FROM
                        `{corpus_table_sentences}` as S
                    WHERE
                        S.id IN {ids_list}
                )"""
            )
            counts.append(
                f"""(
                    SELECT
                        '{utils.sql_escape(corpus)}' AS corpus,
                        COUNT(*) AS freq
                    FROM
                        `{corpus_table_sentences}` as S
                    WHERE
                        S.id IN {ids_list}
                )"""
            )

        count_rows = await _fetch_mappings(conn, " UNION ALL ".join(counts))
        hits_by_corpus = {row["corpus"]: int(row["freq"]) for row in count_rows}
        sentence_rows = await _fetch_mappings(conn, " UNION ALL ".join(selects) + f" LIMIT {offset}, {limit}")
        if ctx.common.debug:
            debug["sql_time"] = time.perf_counter() - sql_query_start_time

    corpora_dict: dict[str, dict[str, list[tuple[int, int]]]] = {}
    for row in sentence_rows:
        corpora_dict.setdefault(row["corpus"], {}).setdefault(row["sentence"], []).append((row["start"], row["end"]))

    result["total_hits"] = sum(hits_by_corpus.values())
    result["hits_by_corpus"] = hits_by_corpus
    result["corpus_order"] = corpora
    if not corpora_dict:
        if ctx.common.debug:
            result["debug"] = debug
        return result

    cqp_query_start_time = time.perf_counter()
    for corpus, sids in sorted(corpora_dict.items(), key=operator.itemgetter(0)):
        if abort_signal and abort_signal.is_set():
            return result
        cqp = '<sentence_id="{}"> []* </sentence_id> within sentence'.format("|".join(set(sids.keys())))
        concordance_params = replace(
            request_state.concordance_params,
            corpora=[corpus],
            cqp_query=[cqp],
        )
        result_temp = await utils.async_generator_to_dict(
            concordance.perform_query(concordance_params, ctx, abort_signal=abort_signal)
        )

        # Loop backwards since we might be adding new items
        for i in range(len(result_temp["kwic"]) - 1, -1, -1):
            sentence = result_temp["kwic"][i]
            sid = sentence["structs"]["sentence_id"]
            relation_positions = sids[sid][0]
            sentence_start = sentence["matches"][0]["start"]
            sentence_position = sentence["matches"][0].get("position")
            sentence["matches"][0]["start"] = sentence_start + min(map(int, relation_positions)) - 1
            sentence["matches"][0]["end"] = sentence_start + max(map(int, relation_positions))
            if sentence_position is not None:
                sentence["matches"][0]["position"] = sentence_position + min(map(int, relation_positions)) - 1

            # If the same relation appears more than once in the same sentence,
            # append copies of the sentence as separate results
            for relation_positions in sids[sid][1:]:
                copy_sentence = deepcopy(sentence)
                copy_sentence["matches"][0]["start"] = sentence_start + min(map(int, relation_positions)) - 1
                copy_sentence["matches"][0]["end"] = sentence_start + max(map(int, relation_positions))
                if sentence_position is not None:
                    copy_sentence["matches"][0]["position"] = sentence_position + min(map(int, relation_positions)) - 1
                result_temp["kwic"].insert(i + 1, copy_sentence)

        result["kwic"].extend(result_temp["kwic"])
    if ctx.common.debug:
        debug["cqp_time"] = time.perf_counter() - cqp_query_start_time
        result["debug"] = debug
    return result


async def _relations_sentences_stream(
    ctx: CtxDep,
    request_state: _RelationSentenceRequestState,
    offset: int,
    limit: int,
    yearly: bool,
    abort_signal: AbortSignal | None = None,
) -> AsyncIterator[dict]:
    """Run the relation-sentence query while retaining streaming keepalives.

    Yields:
        A dictionary containing the matching sentences and metadata.
    """
    yield await _relations_sentences_impl(
        ctx=ctx,
        request_state=request_state,
        offset=offset,
        limit=limit,
        yearly=yearly,
        abort_signal=abort_signal,
    )


class RelationSentencesRequest(RequestModel):
    """Request for dependency relation example sentences."""

    json_array_fields = frozenset({"sources", "attributes", "struct_attributes"})

    sources: SourcesParam
    offset: RelationsOffsetParam = 0
    limit: RelationsLimitParam = 10
    attributes: concordance.AttributesParam = Field(["word"])
    struct_attributes: RelationsStructAttributesParam = Field(["sentence_id"])
    default_context: params.DefaultContextParam = "1 sentence"


class RelationTimeSentencesRequest(RelationSentencesRequest):
    """Request for time-split dependency relation example sentences."""


class RelationSentencesQuery(QueryRequestModel, RelationSentencesRequest):
    """GET query for dependency relation example sentences."""

    csv_fields = RelationSentencesRequest.json_array_fields


class RelationTimeSentencesQuery(QueryRequestModel, RelationTimeSentencesRequest):
    """GET query for time-split dependency relation example sentences."""

    csv_fields = RelationTimeSentencesRequest.json_array_fields


@router.get(
    "/dependency-relations/sentences",
    response_model=None,
    responses=docs_response(RelationsSentencesResponse, corpus_authorization=True, cqp_error=True),
    summary="Dependency Relations Sentences",
    description=DEPENDENCY_RELATIONS_SENTENCES_DESCRIPTION,
    operation_id="get_dependency_relations_sentences",
)
@api_handler
async def relations_sentences_get(
    ctx: QueryCtxDep,
    query: Annotated[RelationSentencesQuery, Query()],
    abort_signal: AbortDep = None,
) -> AsyncIterator[dict]:
    """Find dependency relation sentences selected with query parameters.

    Returns:
        The relation-sentence result stream.
    """
    return await _relations_sentences(
        ctx, query.to_request(RelationSentencesRequest), yearly=False, abort_signal=abort_signal
    )


@router.post(
    "/dependency-relations/sentences",
    response_model=None,
    responses=docs_response(RelationsSentencesResponse, corpus_authorization=True, cqp_error=True),
    summary="Dependency Relations Sentences",
    description=DEPENDENCY_RELATIONS_SENTENCES_DESCRIPTION,
    operation_id="post_dependency_relations_sentences",
)
@api_handler
async def relations_sentences_post(
    ctx: CtxDep, request: RelationSentencesRequest, abort_signal: AbortDep = None
) -> AsyncIterator[dict]:
    """Find dependency relation sentences selected with the given parameters.

    Returns:
        The relation-sentence result stream.
    """
    return await _relations_sentences(ctx, request, yearly=False, abort_signal=abort_signal)


async def _relations_sentences(
    ctx: CtxDep,
    request: RelationSentencesRequest,
    *,
    yearly: bool,
    abort_signal: AbortSignal | None,
) -> AsyncIterator[dict]:
    """Find sentences containing relations from dependency relations source IDs.

    Args:
        ctx: Common dependencies.
        request: Validated relation-sentence request.
        yearly: Whether to use time-split relation tables.
        abort_signal: Optional signal for aborting long-running operations.

    Returns:
        An async iterator yielding the sentences and related metadata.
    """
    request_state = await _prepare_relation_sentence_request(
        ctx,
        request.sources,
        request.limit,
        request.attributes,
        request.struct_attributes,
        request.default_context,
    )
    return _relations_sentences_stream(
        ctx=ctx,
        request_state=request_state,
        offset=request.offset,
        limit=request.limit,
        yearly=yearly,
        abort_signal=abort_signal,
    )


@router.get(
    "/dependency-relations/time/sentences",
    response_model=None,
    responses=docs_response(RelationsSentencesResponse, corpus_authorization=True, cqp_error=True),
    summary="Dependency Relations Time Sentences",
    description=DEPENDENCY_RELATIONS_TIME_SENTENCES_DESCRIPTION,
    operation_id="get_dependency_relations_time_sentences",
)
@api_handler
async def relations_time_sentences_get(
    ctx: QueryCtxDep,
    query: Annotated[RelationTimeSentencesQuery, Query()],
    abort_signal: AbortDep = None,
) -> AsyncIterator[dict]:
    """Find time-split dependency relation sentences selected with query parameters.

    Returns:
        The relation-sentence result stream.
    """
    return await _relations_sentences(
        ctx, query.to_request(RelationTimeSentencesRequest), yearly=True, abort_signal=abort_signal
    )


@router.post(
    "/dependency-relations/time/sentences",
    response_model=None,
    responses=docs_response(RelationsSentencesResponse, corpus_authorization=True, cqp_error=True),
    summary="Dependency Relations Time Sentences",
    description=DEPENDENCY_RELATIONS_TIME_SENTENCES_DESCRIPTION,
    operation_id="post_dependency_relations_time_sentences",
)
@api_handler
async def relations_time_sentences_post(
    ctx: CtxDep, request: RelationTimeSentencesRequest, abort_signal: AbortDep = None
) -> AsyncIterator[dict]:
    """Find time-split dependency relation sentences selected with the given parameters.

    Returns:
        The relation-sentence result stream.
    """
    return await _relations_sentences(ctx, request, yearly=True, abort_signal=abort_signal)
