"""Routes for retrieving information about the Korp backend and available corpora."""

import importlib.metadata
from collections.abc import AsyncIterator, Mapping
from typing import Annotated, Any

import anyio.to_thread
from fastapi import APIRouter, Query
from pydantic import Field
from pydantic.json_schema import SkipJsonSchema

from korp import auth, caching, cqp, handler, utils
from korp.api import params, schemas
from korp.api.requests import QueryRequestModel, RequestModel
from korp.dependencies import CtxDep, QueryCtxDep
from korp.handler import api_handler
from korp.memcached import CacheError

router = APIRouter(tags=["Corpus Information"])

INFO_DESCRIPTION = """Get general information about the Korp backend.

The response contains the backend version, the CQP version reported by Corpus Workbench, all corpora available on the
server, and the subset of those corpora that require authorization.

By default, the corpora are those in the Corpus Workbench registry, including any whose data cannot be read. With
`exclude_undefined_corpora`, those corpora are left out, also from the protected corpora, but the request is slower
when there are many corpora.
"""

CORPUS_INFO_DESCRIPTION = """Fetch Corpus Workbench metadata for one or more corpora.

For each requested corpus, the response contains the positional, structural, and alignment CWB attributes reported by
CQP. These are the encoded fields used to expose corpus data, including annotations. The response also includes
key-value metadata from CQP's `info` command and the corpus `.info` file. Known metadata keys are exposed in
snake_case, including `name`, `size`, `charset`, `protected`, `sentences`, `first_date`, `last_date`, and `updated`.
Installation-specific keys are preserved under `additional` with their original names.

The `total_size` and `total_sentences` fields sum the corresponding values for the requested corpora.

If a requested corpus is undefined, that is, it has no registry file, Corpus Workbench cannot read its data or its id
is not valid in CQP, the response is an error, unless `report_undefined_corpora` is true. Then the response contains the
other corpora, and the undefined ones are listed in `undefined_corpora`.
"""


class InfoResponse(schemas.CommonResponse):
    """Response model for `/info` route."""

    version: str = Field(
        ..., description="Version of the Korp backend.", examples=[importlib.metadata.version("korp-backend")]
    )
    cqp_version: str = Field(
        ..., description="CQP version reported by Corpus Workbench.", examples=["CQP version 3.5.1"]
    )
    corpora: list[str] = Field(
        ...,
        description=(
            "Corpus ids in the Corpus Workbench registry of this backend; with `exclude_undefined_corpora`, without "
            "those whose data cannot be read."
        ),
        examples=[["romi", "parole"]],
    )
    protected_corpora: list[str] = Field(
        ...,
        description="Corpus ids that require authorization, also those not in `corpora`.",
        examples=[["classified", "mydiary"]],
    )


class CorpusAttributes(schemas.ResponseModel):
    """CWB attribute names available in a corpus."""

    positional: list[str] = Field(
        ...,
        description="Names of positional CWB attributes, i.e. token-level annotations.",
        examples=[["word", "lemma", "pos"]],
    )
    structural: list[str] = Field(
        ...,
        description=("Names of structural CWB attributes, usually sentence-, text-, or document-level annotations."),
        examples=[["text", "text_id", "sentence", "sentence_id"]],
    )
    alignment: list[str] = Field(
        ...,
        description="Names of alignment CWB attributes for linked corpora.",
        examples=[["link_n"]],
    )


class CorpusWorkbenchInfo(schemas.ResponseModel):
    """Corpus metadata returned by CQP."""

    name: str | SkipJsonSchema[None] = Field(
        None,
        description="Corpus name reported by CQP.",
        examples=["romi"],
    )

    size: int | SkipJsonSchema[None] = Field(
        None,
        description="Number of tokens in the corpus.",
        examples=[57169],
    )
    charset: str | SkipJsonSchema[None] = Field(
        None,
        description="Character encoding of the corpus.",
        examples=["utf8"],
    )
    protected: bool | SkipJsonSchema[None] = Field(
        None,
        description="Whether the corpus requires authorization.",
        examples=[True],
    )
    sentences: int | SkipJsonSchema[None] = Field(
        None,
        description="Number of sentences in the corpus, if available.",
        examples=[83643],
    )
    first_date: str | SkipJsonSchema[None] = Field(
        None,
        description="Date and time of the oldest dated text in the corpus, if available.",
        examples=["1976-01-01 00:00:00"],
    )
    last_date: str | SkipJsonSchema[None] = Field(
        None,
        description="Date and time of the newest dated text in the corpus, if available.",
        examples=["1990-12-31 23:59:59"],
    )
    updated: str | SkipJsonSchema[None] = Field(
        None,
        description="Date when the corpus was last updated, if available.",
        examples=["2018-05-13"],
    )
    additional: dict[str, Any] = Field(
        default_factory=dict,
        description="Installation-specific metadata with the original CWB key names.",
    )


class CorpusInfoData(schemas.ResponseModel):
    """Information for a single corpus."""

    attrs: CorpusAttributes = Field(..., description="CWB attribute names available in the corpus.")
    info: CorpusWorkbenchInfo = Field(..., description="Corpus metadata from CQP and the corpus `.info` file.")


class CorpusInfoResponse(schemas.CommonResponse):
    """Response model for `/corpora/info` route."""

    corpora: dict[str, CorpusInfoData] = Field(
        ...,
        description="Corpus information keyed by corpus id.",
    )
    total_size: int = Field(..., description="Total number of tokens in the requested corpora.", examples=[82762958])
    total_sentences: int = Field(
        ...,
        description="Total number of sentences in the requested corpora.",
        examples=[326556],
    )
    undefined_corpora: list[str] | SkipJsonSchema[None] = Field(
        None,
        description=(
            "Requested corpus ids that are undefined, not included in `corpora`, in alphabetical order. Included only "
            "with `report_undefined_corpora`."
        ),
        examples=[["oldcorpus"]],
    )


_KNOWN_INFO_KEYS = {
    "name": "name",
    "size": "size",
    "charset": "charset",
    "protected": "protected",
    "sentences": "sentences",
    "firstdate": "first_date",
    "lastdate": "last_date",
    "updated": "updated",
}


def _parse_cwb_info_value(key: str, value: str) -> Any:
    """Convert known numeric and boolean CWB metadata values to native types.

    Returns:
        The converted metadata value.
    """
    key_casefolded = key.casefold()
    if key_casefolded in {"size", "sentences"} and value.isdigit():
        return int(value)
    if key_casefolded == "protected" and value.casefold() in {"true", "false"}:
        return value.casefold() == "true"
    return value


def _normalize_cwb_info(raw_info: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize known CWB metadata keys and preserve unknown keys under `additional`.

    Returns:
        Normalized metadata mapping.
    """
    normalized: dict[str, Any] = {}
    additional: dict[str, Any] = {}

    for key, value in raw_info.items():
        normalized_key = _KNOWN_INFO_KEYS.get(key.casefold()) if isinstance(key, str) else None
        if normalized_key is None:
            additional[key] = value
        else:
            normalized_value = _parse_cwb_info_value(normalized_key, value) if isinstance(value, str) else value
            normalized[normalized_key] = (
                utils.normalize_corpus_id(normalized_value)
                if normalized_key == "name" and isinstance(normalized_value, str)
                else normalized_value
            )

    normalized["additional"] = additional
    return normalized


async def _split_undefined_corpora(ctx: CtxDep, corpora: list[str], select_in_cqp: bool) -> tuple[list[str], list[str]]:
    """Split corpora into defined and undefined ones, caching the result of the CQP check if caching is enabled.

    Args:
        ctx: The request context.
        corpora: The ids of the corpora to check.
        select_in_cqp: Whether to select each corpus in CQP instead of only checking that it has a registry file; see
            `CWB.find_undefined_corpora`, which then raises `CQPError` if CQP terminates before it has selected every
            corpus.

    Returns:
        The defined and the undefined corpora, both in the order of `corpora`.
    """
    # Checking only the registry files takes about as long as a cache lookup, so its result is not cached
    use_cache = select_in_cqp and ctx.common.cache
    cache_key = ""
    undefined: list[str] | None = None
    if use_cache:
        cache_prefix = await caching.cache_prefix(ctx.cache)
        cache_key = f"{cache_prefix}:undefined_corpora_{utils.get_hash(sorted(corpora))}"
        undefined = await ctx.cache.get(cache_key)

    if undefined is None:
        undefined = await anyio.to_thread.run_sync(ctx.cwb.find_undefined_corpora, corpora, select_in_cqp)
        if use_cache:
            try:
                await ctx.cache.add(cache_key, undefined)
            except CacheError:
                pass

    undefined_set = set(undefined)
    return [c for c in corpora if c not in undefined_set], [c for c in corpora if c in undefined_set]


class InfoQuery(QueryRequestModel):
    """GET query for general information about the Korp backend."""

    exclude_undefined_corpora: params.ExcludeUndefinedCorporaParam = False


# The "/" alias is just for convenience and is not documented. API clients should use "/info" instead.
@router.get("/", response_model=None, include_in_schema=False)
@router.get(
    "/info",
    name="General Information",
    response_model=None,
    responses=handler.docs_response(InfoResponse, cqp_error=True),
    summary="General Information",
    description=INFO_DESCRIPTION,
    operation_id="get_info",
)
@api_handler
async def info(
    ctx: QueryCtxDep,
    query: Annotated[InfoQuery, Query()],
) -> AsyncIterator[dict]:
    """Get general information about the Korp backend and available corpora.

    Yields:
        Info about the Korp backend and available corpora.
    """
    cache = ctx.cache
    cache_key = ""
    if ctx.common.cache:
        cache_prefix = await caching.cache_prefix(cache)
        cache_key = f"{cache_prefix}:info{'_exclude_undefined_corpora' if query.exclude_undefined_corpora else ''}"
        cached_result = await cache.get(cache_key)
        if cached_result:
            if ctx.common.debug:
                cached_result.setdefault("debug", {})
                cached_result["debug"]["cache_read"] = True
            yield cached_result
            return

    cwb_corpora = ctx.cwb.run_cqp("show corpora;")
    version = next(cwb_corpora)
    corpora = [utils.normalize_corpus_id(corpus) for corpus in cwb_corpora]
    protected = await auth.get_protected_corpora(ctx)
    if query.exclude_undefined_corpora:
        # `show corpora` lists every corpus in the registry, also those whose data CQP cannot read. All of them have a
        # registry file, so only the CQP check can find undefined ones. Its result is not cached separately, as the
        # result of `/info` is cached.
        undefined = set(await anyio.to_thread.run_sync(ctx.cwb.find_undefined_corpora, corpora))
        corpora = [corpus for corpus in corpora if corpus not in undefined]
        # Leave out the undefined corpora also from the protected ones. Protected corpora not in the registry at all are
        # kept, as without `exclude_undefined_corpora`.
        protected = [corpus for corpus in protected if corpus not in undefined]

    result: dict[str, Any] = {
        "version": importlib.metadata.version("korp-backend"),
        "cqp_version": version,
        "corpora": corpora,
        "protected_corpora": protected,
    }

    if ctx.common.cache:
        try:
            added = await cache.add(cache_key, result)
        except CacheError:
            added = False
        if added and ctx.common.debug:
            result.setdefault("debug", {})
            result["debug"]["cache_saved"] = True

    yield result


class CorpusInfoRequest(RequestModel):
    """Request for information about selected corpora."""

    json_array_fields = frozenset({"corpora"})

    corpora: params.CorporaParam
    report_undefined_corpora: params.ReportUndefinedCorporaParam = False


class CorpusInfoQuery(QueryRequestModel, CorpusInfoRequest):
    """GET query for information about selected corpora."""

    csv_fields = CorpusInfoRequest.json_array_fields


@router.get(
    "/corpora/info",
    response_model=None,
    responses=handler.docs_response(CorpusInfoResponse, cqp_error=True),
    name="Corpus Information",
    summary="Corpus Information",
    description=CORPUS_INFO_DESCRIPTION,
    operation_id="get_corpora_info",
)
@api_handler
async def corpus_info_get(
    ctx: QueryCtxDep,
    query: Annotated[CorpusInfoQuery, Query()],
) -> AsyncIterator[dict]:
    """Get information about a specific corpus or corpora.

    Yields:
        Information about the specified corpus or corpora.
    """
    yield await _get_requested_corpus_info(ctx, query)


@router.post(
    "/corpora/info",
    response_model=None,
    responses=handler.docs_response(CorpusInfoResponse, cqp_error=True),
    name="Corpus Information",
    summary="Corpus Information",
    description=CORPUS_INFO_DESCRIPTION,
    operation_id="post_corpora_info",
)
@api_handler
async def corpus_info_post(ctx: CtxDep, request: CorpusInfoRequest) -> AsyncIterator[dict]:
    """Get information about a specific corpus or corpora.

    Yields:
        Information about the selected corpora.
    """
    yield await _get_requested_corpus_info(ctx, request)


async def _get_requested_corpus_info(ctx: CtxDep, request: CorpusInfoRequest) -> dict:
    """Get information about the corpora in `request`, reporting undefined corpora if requested.

    Args:
        ctx: The request context.
        request: The request for corpus information.

    Returns:
        Information about the requested corpora; with `report_undefined_corpora`, about the defined ones, and the
        undefined ones in `undefined_corpora`.

    Raises:
        CQPError: If getting the information fails; with `report_undefined_corpora`, only if the failure is not
            caused by an undefined corpus, or if CQP terminates while checking the corpora.
    """
    if not request.report_undefined_corpora:
        return await get_corpus_info(ctx, request.corpora)
    # First only check that the corpora have registry files, which is fast. Only if getting the information then
    # fails, select each corpus in CQP to find also those whose data cannot be read.
    corpora, undefined = await _split_undefined_corpora(ctx, request.corpora, select_in_cqp=False)
    try:
        corpus_info = await get_corpus_info(ctx, corpora)
    except cqp.CQPError:
        # The error message does not tell reliably whether the error is caused by an undefined corpus, as CWB may
        # print other errors first, so select the corpora in CQP to find out. That also finds the corpora without a
        # registry file.
        defined, undefined = await _split_undefined_corpora(ctx, request.corpora, select_in_cqp=True)
        if defined == corpora:
            # No further undefined corpus, so the error has another cause
            raise
        corpus_info = await get_corpus_info(ctx, defined)
    return {**corpus_info, "undefined_corpora": undefined}


async def get_corpus_info(ctx: CtxDep, corpora: list[str], no_combined_cache: bool = False) -> dict:
    """Get information about a specific corpus or corpora.

    Args:
        ctx: The request context.
        corpora: List of corpora.
        no_combined_cache: If True, do not use combined caching for multiple corpora.

    Returns:
        Information about the specified corpus or corpora.
    """
    cache = ctx.cache
    save_cache: list[str] = []
    all_prefixes: dict[str, str] = {}
    combined_cache_key = ""

    if ctx.common.cache:
        all_prefixes = await caching.cache_prefix(cache, ["multi", *corpora])

        checksum_combined = utils.get_hash((sorted(corpora),))
        combined_cache_key = f"{all_prefixes['multi']}:info_{checksum_combined}"

        # Check if whole query is cached
        if cached_result := await cache.get(combined_cache_key):
            if ctx.common.debug:
                cached_result.setdefault("debug", {})
                cached_result["debug"]["cache_read"] = True
                cached_result["debug"]["checksum"] = checksum_combined
            return cached_result

    result: dict[str, Any] = {"corpora": {}}
    total_size = 0
    total_sentences = 0

    if ctx.common.cache:
        memcached_keys = {f"{all_prefixes[c]}:info": c for c in corpora}
        cached_corpora = await cache.get_many(memcached_keys.keys())

        for key, c in memcached_keys.items():
            if key in cached_corpora:
                result["corpora"][c] = cached_corpora[key]
            else:
                save_cache.append(c)

    uncached_corpora = [c for c in corpora if c not in result["corpora"]]
    memcached_data = {}

    if uncached_corpora:
        cmd: list[str] = []
        for c in uncached_corpora:
            cmd += [f"{c.upper()};"]
            cmd += ctx.cwb.show_attributes()
            cmd += ["info; .EOL.;"]

        cmd += ["exit;"]

        # Call the CQP binary
        lines = ctx.cwb.run_cqp(cmd)

        # Skip CQP version
        next(lines)

        for c in uncached_corpora:
            # Read attributes
            cwb_attrs = ctx.cwb.read_attributes(lines)
            attrs = {
                "positional": cwb_attrs["p"],
                "structural": cwb_attrs["s"],
                "alignment": [utils.normalize_corpus_id(corpus) for corpus in cwb_attrs["a"]],
            }

            # Corpus information
            cwb_info: dict[str, Any] = {}

            for line in lines:
                if line == cqp.END_OF_LINE:
                    break
                if ":" in line and not line.endswith(":"):
                    infokey, infoval = (x.strip() for x in line.split(":", 1))
                    cwb_info[infokey] = _parse_cwb_info_value(infokey, infoval)

            result["corpora"][c] = {"attrs": attrs, "info": _normalize_cwb_info(cwb_info)}
            if c in save_cache:
                memcached_data[f"{all_prefixes[c]}:info"] = result["corpora"][c]

    for c in corpora:
        info = result["corpora"][c]["info"]
        total_size += info["size"]
        sentences = info.get("sentences", 0)
        if isinstance(sentences, int):
            total_sentences += sentences

    if memcached_data:
        await cache.set_many(memcached_data)

    result["total_size"] = total_size
    result["total_sentences"] = total_sentences

    if ctx.common.cache and not no_combined_cache:
        # Cache whole query
        try:
            saved = await cache.add(combined_cache_key, result)
        except CacheError:
            pass
        else:
            if saved and ctx.common.debug:
                result.setdefault("debug", {})
                result["debug"]["cache_saved"] = True
    return result
