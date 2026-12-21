"""Router for log-likelihood comparison."""

import asyncio
import dataclasses
import math
from collections import defaultdict
from collections.abc import AsyncIterator
from typing import Annotated, Self, TypeAlias, TypedDict

from fastapi import APIRouter, Query
from pydantic import AfterValidator, BeforeValidator, Field, model_validator
from pydantic.json_schema import SkipJsonSchema

from korp import auth, query_translation, utils
from korp.api import params, schemas
from korp.api.requests import QueryRequestModel, RequestModel
from korp.dependencies import AbortDep, AbortSignal, CtxDep, QueryCtxDep
from korp.handler import api_handler, docs_response

from . import frequencies

router = APIRouter(tags=["Statistics"])

LOGLIKE_DESCRIPTION = """Compare two searches with log-likelihood.

The route first counts the requested CWB attribute values in two sets, then calculates a log-likelihood score for each
value. By default, values are grouped by `word`; use `group_by` and `group_by_struct` to compare other positional or
structural CWB attributes.

The sign of each score shows which set the value is relatively more prominent in:

- Negative values are more prominent in set 1.
- Positive values are more prominent in set 2.
- Larger absolute values indicate a stronger difference between the sets.

Each result row contains the grouped value, its log-likelihood score, and the absolute frequencies used from each set.
`average` is the average absolute log-likelihood score before the result list is split by sign and limited.

By default, up to 15 values are returned from each side of the comparison. Use `max_results` to change this limit. For
example, `max_results=10` can return up to ten set-1-prominent values and ten set-2-prominent values. Use
`max_results=0` for no limit.

The results are sorted by absolute log-likelihood score, so the most prominent values from each set are returned first.

Most grouping and value-normalization parameters are shared with `/frequencies`, including `group_by`,
`group_by_struct`, `ignore_case`, `split`, `strip_suffix`, `max_values_per_set`, `within`, and
`default_within`.

### Example

Compare nouns in two corpora and return up to ten values from each side:

`/log-likelihood?set1_cqp=[pos="NN"]&set2_cqp=[pos="NN"]&group_by=word&max_results=10&set1_corpora=romi&set2_corpora=gp2012`
"""

Set1CQPParam: TypeAlias = Annotated[
    params.NonEmptyString | SkipJsonSchema[None],
    Query(
        description="CQP query for set 1.",
        examples=['[pos="NN"]'],
    ),
]

Set2CQPParam: TypeAlias = Annotated[
    params.NonEmptyString | SkipJsonSchema[None],
    Query(
        description="CQP query for set 2.",
        examples=['[pos="NN"]'],
    ),
]

Set1CorporaParam: TypeAlias = Annotated[
    list[params.CorpusId],
    Query(description="Corpora for set 1.", examples=[["romi", "suc3"]], min_length=1),
    BeforeValidator(utils.split_csv),
    AfterValidator(lambda v: sorted({utils.normalize_corpus_id(x) for x in v})),
]

Set2CorporaParam: TypeAlias = Annotated[
    list[params.CorpusId],
    Query(description="Corpora for set 2.", examples=[["gp2012"]], min_length=1),
    BeforeValidator(utils.split_csv),
    AfterValidator(lambda v: sorted({utils.normalize_corpus_id(x) for x in v})),
]

MaxResultsParam: TypeAlias = Annotated[
    int,
    Query(
        description="Maximum number of results to return from each side of the comparison. Use `0` for no limit.",
        ge=0,
        examples=[15],
    ),
]


_FrequencyKey: TypeAlias = tuple[tuple[str, tuple[str, ...]], ...]


class _FrequencySet(TypedDict):
    total: int
    freq: dict[_FrequencyKey, int]


class LogLikelihoodRow(schemas.ResponseModel):
    """A log-likelihood result row."""

    value: dict[str, list[str]] = Field(
        ...,
        description=(
            "Grouped CWB attribute values. Every value is an array: positional values contain one value per token in "
            "the match, while structural values normally contain one value."
        ),
        examples=[{"word": ["cat"]}, {"word": ["run"], "pos": ["VB"]}],
    )
    score: float = Field(
        ...,
        description=(
            "Log-likelihood score. Negative values are more prominent in set 1; positive values are more prominent "
            "in set 2."
        ),
        examples=[-5.43],
    )
    set1: int = Field(..., description="Absolute frequency in set 1.", examples=[447])
    set2: int = Field(..., description="Absolute frequency in set 2.", examples=[254])


class LogLikelihoodResponse(schemas.CommonResponse):
    """Response model for `/log-likelihood` route."""

    average: float = Field(
        ...,
        description="Average absolute log-likelihood score across all compared values before result limiting.",
        examples=[12.43],
    )
    results: list[LogLikelihoodRow] = Field(
        ...,
        description="Log-likelihood rows for the returned values.",
        examples=[[{"value": {"word": ["cat"]}, "score": -5.43, "set1": 447, "set2": 254}]],
    )


class LogLikelihoodRequest(RequestModel):
    """Request for a log-likelihood comparison."""

    json_array_fields = frozenset(
        {
            "set1_corpora",
            "set2_corpora",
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

    set1_cqp: Set1CQPParam = None
    set2_cqp: Set2CQPParam = None
    set1_query: params.TranslationQueryParam = None
    set1_query_language: params.QueryLanguageParam = None
    set2_query: params.TranslationQueryParam = None
    set2_query_language: params.QueryLanguageParam = None
    set1_corpora: Set1CorporaParam
    set2_corpora: Set2CorporaParam
    max_results: MaxResultsParam = 15
    group_by: frequencies.GroupByParam = None
    group_by_struct: frequencies.GroupByStructParam = None
    within: params.WithinParam = None
    default_within: params.DefaultWithinParam = None
    ignore_case: frequencies.IgnoreCaseParam = None
    relative_to_struct: frequencies.RelativeToStructParam = None
    split: params.SplitParam = None
    strip_suffix: frequencies.StripSuffixParam = None
    max_values_per_set: frequencies.MaxValuesPerSetParam = None
    expand_prequeries: params.ExpandPrequeriesParam = True

    @model_validator(mode="after")
    def validate_queries(self) -> Self:
        """Validate each set's input selection.

        Returns:
            The validated request.
        """
        query_translation.validate_query_input(self.set1_cqp, self.set1_query, self.set1_query_language, prefix="set1_")
        query_translation.validate_query_input(self.set2_cqp, self.set2_query, self.set2_query_language, prefix="set2_")
        return self


class LogLikelihoodQuery(QueryRequestModel, LogLikelihoodRequest):
    """GET query for a log-likelihood comparison."""

    csv_fields = LogLikelihoodRequest.json_array_fields


@dataclasses.dataclass(frozen=True, slots=True)
class _LogLikelihoodRequestState:
    """Validated state shared by the log-likelihood route and its stream."""

    frequency_params: frequencies.FrequencyParameters
    set1_corpora: list[str]
    set2_corpora: list[str]


async def _log_likelihood_stream(
    ctx: CtxDep,
    request_state: _LogLikelihoodRequestState,
    set1_cqp: str,
    set2_cqp: str,
    max_results: int | None = None,
    abort_signal: AbortDep = None,
) -> AsyncIterator[dict]:
    """Stream a log-likelihood comparison from validated request state.

    Yields:
        A dictionary with log-likelihood results.
    """
    frequency_params = request_state.frequency_params

    # Handle parameters specific to log-likelihood
    set1_corpora = request_state.set1_corpora
    set2_corpora = request_state.set2_corpora

    corpora = set(set1_corpora).union(set2_corpora)

    same_cqp = set1_cqp == set2_cqp

    def _make_freq_key(value: dict[str, list[str]]) -> _FrequencyKey:
        """Create a hashable frequency key from a frequency result row's value dict.

        Args:
            value: A dict mapping CWB attribute names to arrays of values.

        Returns:
            A sorted tuple of (attr_name, values_tuple) pairs.
        """
        return tuple((k, tuple(v)) for k, v in sorted(value.items()))

    def compute_loglike(wf1: int, tot1: int, wf2: int, tot2: int) -> float:
        """Compute log-likelihood for a single pair.

        Args:
            wf1: Word frequency in set 1.
            tot1: Total word count in set 1.
            wf2: Word frequency in set 2.
            tot2: Total word count in set 2.

        Returns:
            Log-likelihood value.
        """
        # Expected frequencies
        wf_total = wf1 + wf2
        tot_total = tot1 + tot2
        e1 = wf_total * (tot1 / tot_total)
        e2 = wf_total * (tot2 / tot_total)

        (l1, l2) = (0, 0)
        if wf1 > 0:
            l1 = wf1 * math.log(wf1 / e1)
        if wf2 > 0:
            l2 = wf2 * math.log(wf2 / e2)
        loglike = 2 * (l1 + l2)
        return round(loglike, 2)

    def compute_list(
        d1: dict[_FrequencyKey, int], tot1: int, ref: dict[_FrequencyKey, int], reftot: int
    ) -> list[tuple[float, _FrequencyKey]]:
        """Compute log-likelihood for grouped values.

        Args:
            d1: Grouped-value frequency dictionary for set 1.
            tot1: Total word count for set 1.
            ref: Grouped-value frequency dictionary for set 2.
            reftot: Total word count for set 2.

        Returns:
            List of tuples (log-likelihood, grouped value key), sorted by log-likelihood descending.
        """
        all_words = d1.keys() | ref.keys()
        result = [(compute_loglike(d1.get(w, 0), tot1, ref.get(w, 0), reftot), w) for w in all_words]
        result.sort(reverse=True)
        return result

    def compute_ll_stats(
        ll_list: list[tuple[float, _FrequencyKey]],
        count: int | None,
        sets: list[_FrequencySet],
    ) -> tuple[list[tuple[float, _FrequencyKey]], float]:
        """Calculate average and truncate the grouped-value list.

        Values more prominent in set 1 get a negated log-likelihood value.

        Args:
            ll_list: List of tuples (log-likelihood, grouped value key).
            count: Maximum number of values to include from each set, or `None` for no limit.
            sets: List of two dictionaries with 'total' and 'freq' keys for each set.

        Returns:
            A tuple containing:
                - Truncated list of tuples (log-likelihood, grouped value key).
                - Average log-likelihood.
        """
        new_list = []
        set1count, set2count = 0, 0

        for ll, w in ll_list:
            freq1 = sets[0]["freq"].get(w, 0)
            freq2 = sets[1]["freq"].get(w, 0)
            in_set1 = freq1 and (not freq2 or freq1 / sets[0]["total"] > freq2 / sets[1]["total"])

            if in_set1:
                set1count += 1
                if count is None or set1count <= count:
                    new_list.append((-ll, w))
            else:
                set2count += 1
                if count is None or set2count <= count:
                    new_list.append((ll, w))

            if count is not None and set1count >= count and set2count >= count:
                break

        avg = round(sum(ll for ll, _ in ll_list) / len(ll_list), 2) if ll_list else 0.0
        return new_list, avg

    result = {}
    sets: list[_FrequencySet]

    # If same CQP for both sets, handle as one query for better performance
    if same_cqp:
        frequency_params.cqp_query = [set1_cqp]
        frequency_params.corpora = list(corpora)
        frequency_result = await utils.async_generator_to_dict(
            frequencies.perform_frequency_query(frequency_params, ctx, abort_signal)
        )

        statistics = frequency_result["results"][0]
        sets = [{"total": 0, "freq": defaultdict(int)}, {"total": 0, "freq": defaultdict(int)}]
        for i, cset in enumerate((set1_corpora, set2_corpora)):
            sets[i]["total"] = sum(statistics["corpora"][corpus]["sums"]["absolute"] for corpus in cset)
            for row in statistics["rows"]:
                count = sum(row["corpora"][corpus]["absolute"] for corpus in cset if corpus in row["corpora"])
                if count:
                    sets[i]["freq"][_make_freq_key(row["value"])] = count

    else:
        frequency_params_2 = dataclasses.replace(frequency_params)
        frequency_params.corpora = set1_corpora
        frequency_params.cqp_query = [set1_cqp]
        frequency_params_2.corpora = set2_corpora
        frequency_params_2.cqp_query = [set2_cqp]
        frequency_result_1, frequency_result_2 = await asyncio.gather(
            utils.async_generator_to_dict(frequencies.perform_frequency_query(frequency_params, ctx, abort_signal)),
            utils.async_generator_to_dict(frequencies.perform_frequency_query(frequency_params_2, ctx, abort_signal)),
        )

        sets = [{"total": 0, "freq": {}}, {"total": 0, "freq": {}}]
        for i, res in enumerate((frequency_result_1, frequency_result_2)):
            statistics = res["results"][0]
            sets[i]["total"] = statistics["combined"]["sums"]["absolute"]
            sets[i]["freq"] = {_make_freq_key(row["value"]): row["combined"]["absolute"] for row in statistics["rows"]}

    ll_list = compute_list(sets[0]["freq"], sets[0]["total"], sets[1]["freq"], sets[1]["total"])
    ws, avg = compute_ll_stats(ll_list, max_results, sets)

    result["average"] = avg
    result["results"] = []

    for ll, w in ws:
        result["results"].append(
            {
                "value": {attribute: list(values) for attribute, values in w},
                "score": ll,
                "set1": sets[0]["freq"].get(w, 0),
                "set2": sets[1]["freq"].get(w, 0),
            }
        )

    yield result


@router.get(
    "/log-likelihood",
    response_model=None,
    responses=docs_response(LogLikelihoodResponse, corpus_authorization=True, cqp_error=True),
    summary="Log-Likelihood Comparison",
    description=LOGLIKE_DESCRIPTION,
    operation_id="get_log_likelihood",
)
@api_handler
async def log_likelihood_get(
    ctx: QueryCtxDep,
    query: Annotated[LogLikelihoodQuery, Query()],
    abort_signal: AbortDep = None,
) -> AsyncIterator[dict]:
    """Compare searches with log-likelihood.

    Returns:
        The log-likelihood result stream.
    """
    return await _log_likelihood(ctx, query.to_request(LogLikelihoodRequest), abort_signal)


@router.post(
    "/log-likelihood",
    response_model=None,
    responses=docs_response(LogLikelihoodResponse, corpus_authorization=True, cqp_error=True),
    summary="Log-Likelihood Comparison",
    description=LOGLIKE_DESCRIPTION,
    operation_id="post_log_likelihood",
)
@api_handler
async def log_likelihood_post(
    ctx: CtxDep, request: LogLikelihoodRequest, abort_signal: AbortDep = None
) -> AsyncIterator[dict]:
    """Compare searches with log-likelihood.

    Returns:
        The log-likelihood result stream.
    """
    return await _log_likelihood(ctx, request, abort_signal)


async def _log_likelihood(
    ctx: CtxDep, request: LogLikelihoodRequest, abort_signal: AbortSignal | None
) -> AsyncIterator[dict]:
    """Do a log-likelihood comparison on two queries.

    Returns:
        An async iterator yielding a dictionary with log-likelihood results.
    """
    corpora = set(request.set1_corpora).union(request.set2_corpora)
    await auth.check_authorization(corpora, ctx)

    updates: dict[str, str | None] = {}
    for prefix, query, language in (
        ("set1", request.set1_query, request.set1_query_language),
        ("set2", request.set2_query, request.set2_query_language),
    ):
        if query is None:
            continue
        assert language is not None
        result = await query_translation.translate_query(ctx, language, query, prefix=f"{prefix}_")
        updates.update({f"{prefix}_cqp": result, f"{prefix}_query": None, f"{prefix}_query_language": None})
    if updates:
        request = request.model_copy(update=updates)
    assert request.set1_cqp is not None
    assert request.set2_cqp is not None

    frequency_params = frequencies.parse_frequency_parameters(
        corpora=list(corpora),
        cqp_query=[],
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
        simple=False,
        expand_prequeries=request.expand_prequeries,
        offset=0,
        limit=None,
    )
    request_state = _LogLikelihoodRequestState(
        frequency_params=frequency_params,
        set1_corpora=request.set1_corpora,
        set2_corpora=request.set2_corpora,
    )
    return _log_likelihood_stream(
        ctx=ctx,
        request_state=request_state,
        set1_cqp=request.set1_cqp,
        set2_cqp=request.set2_cqp,
        max_results=request.max_results or None,
        abort_signal=abort_signal,
    )
