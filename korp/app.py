"""Application factory for the Korp backend FastAPI app."""

from __future__ import annotations

import importlib
import importlib.metadata
import inspect
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from logging import getLogger
from pathlib import Path
from types import MappingProxyType
from typing import Any

from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.routing import APIRoute

from korp import auth, caching, cqp, handler, query_translation
from korp.api.routers import query as query_routes
from korp.api.routers import routers
from korp.config import Settings, settings
from korp.cwb import CWB
from korp.db import MySQL
from korp.memcached import Memcached
from korp.plugin import EMPTY_CONFIG, PluginConfig, freeze_config
from korp.rate_limit import RequestRateLimiter, resolve_rate_limit, resolve_rate_limit_storage_uri

logger = getLogger(__name__)

# Structure for API documentation, defining tags and route order
_API_DOCUMENTATION_STRUCTURE = [
    {
        "name": "Corpus Information",
        "description": "Routes for retrieving corpus metadata and configuration.",
        "routes": ["/info", "/corpora/info", "/attribute-values", "/corpora/config"],
    },
    {
        "name": "Concordance",
        "description": "Routes for retrieving concordance lines and related information.",
        "routes": ["/concordance", "/concordance/sample"],
    },
    {
        "name": "Statistics",
        "description": "Routes for retrieving various corpus statistics.",
        "routes": [
            "/frequencies",
            "/frequencies/corpus",
            "/frequencies/time",
            "/token-distribution",
            "/log-likelihood",
            "/lexeme-counts",
        ],
    },
    {
        "name": "Dependency Relations",
        "description": "Routes for querying dependency relation statistics.",
        "routes": [
            "/dependency-relations",
            "/dependency-relations/time",
            "/dependency-relations/sentences",
            "/dependency-relations/time/sentences",
        ],
    },
    {
        "name": "Query",
        "description": "Routes for translating and optimizing queries.",
        "routes": ["/query/translate", "/query/optimize"],
    },
    {
        "name": "Administration",
        "description": "Routes for administrative tasks.",
        "routes": ["/admin/cache/refresh", "/health"],
    },
]

_OPENAPI_TAGS = [{k: v for k, v in tag.items() if k != "routes"} for tag in _API_DOCUMENTATION_STRUCTURE]


def _register_stream_event_schemas(schema: dict[str, Any]) -> None:
    """Move embedded NDJSON definitions to OpenAPI components and fix their references.

    Raises:
        ValueError: If a stream schema conflicts with an existing component.
    """
    components = schema.setdefault("components", {}).setdefault("schemas", {})

    def component_references(value: Any) -> Any:
        if isinstance(value, str) and value.startswith("#/$defs/"):
            return value.replace("#/$defs/", "#/components/schemas/", 1)
        if isinstance(value, dict):
            return {key: component_references(item) for key, item in value.items()}
        if isinstance(value, list):
            return [component_references(item) for item in value]
        return value

    for path_item in schema["paths"].values():
        for operation in path_item.values():
            if not isinstance(operation, dict):
                continue
            for response in operation.get("responses", {}).values():
                ndjson = response.get("content", {}).get("application/x-ndjson")
                if ndjson is None:
                    continue
                record_schema = ndjson["schema"]
                definitions = record_schema.pop("$defs", None)
                if definitions is None:
                    continue
                for name, definition in definitions.items():
                    if name == "ErrorResponse":
                        continue  # FastAPI already registered this shared response model.
                    registered = component_references(definition)
                    if name in components and components[name] != registered:
                        raise ValueError(f"Conflicting OpenAPI schema component: {name}")
                    if name not in components:
                        components[name] = registered
                ndjson["schema"] = component_references(record_schema)


_DESCRIPTION = """
# Korp Backend API

Korp is a corpus search system developed at [Språkbanken](https://sprakbanken.se/en). The Korp backend API
lets applications query annotated text corpora, inspect corpus metadata, and calculate corpus statistics. It powers the
[Korp frontend](https://github.com/spraakbanken/korp-frontend), and can also be used directly by other applications and
scripts.

Use this API to:

- discover available corpora and their annotations
- run concordance queries and retrieve matching lines with annotations
- frequency query matches, annotation values, and time distributions
- query dependency relation statistics when relation data is configured
- maintain server-side caches

Available corpora, annotations, and optional features depend on the Korp installation you are using.

The [source code](https://github.com/spraakbanken/korp-backend) is available on GitHub under the MIT license.

## Request Methods

Most data-retrieval routes support both `GET` and `POST`. They perform the same operation and return the same response:

- Use `GET` with query parameters for short requests that should be easy to try in a browser, bookmark, or share.
- Use `POST` with an `application/json` body for large requests that may exceed URL length limits, such as searches or
  metadata lookups involving many corpora.

In POST requests, route-specific inputs belong in the JSON body. The response controls `cache`, `debug`, `indent`, and
`stream` remain query parameters for both methods. JSON collections are arrays. GET uses comma-separated values for
unordered collections and repeated parameters for ordered query stages such as `cqp` and `subcqp`.

## Response Format

Responses are ordinary JSON by default. Requests with `stream=true` return an `application/x-ndjson` event stream
instead. Use streaming for long-running queries to receive progress updates, early results, and to keep the connection
alive.

## Return Codes

Ordinary responses are buffered so failures can use their proper HTTP 4xx or 5xx status. All such failures use a shared
Problem Details-style JSON object with `code`, `title`, `status`, and `detail` fields. The `code` is a stable API value,
not a Python exception class name.

With `stream=true`, progress, early results, and keepalives are returned as typed NDJSON events. An error after the
stream has started remains HTTP 200 because its headers are already committed; it is represented by an `error` event
containing the same error object, followed by `complete` with `ok=false`.

Tracebacks are excluded by default. A traceback is returned only when `ERROR_TRACEBACKS_ENABLED=true` on the server and
the request also uses `debug=true`.

## Alternative Query Languages

If query translation plugins are enabled, you can search using languages other than CQP. To do this, provide `query` and
`query_language` instead of `cqp`.

This works with concordance, sample concordance, frequencies, frequency time, and log-likelihood searches.

For searches with multiple query stages, you can specify one language for all queries or a separate language for each.
Queries and languages are paired by their positions in the lists. In GET requests, repeat the parameters for multiple
values. In POST requests, use arrays even when there is only one query.

For log-likelihood searches, use `set1_query` and `set1_query_language` (or the corresponding `set2_` parameters). Each
set can independently use either CQP or an alternative query language.

Query translation only changes how the query is written. Search options such as `within` and `default_within` work as
usual. Alternative queries do not support `free_order=true`, and `subcqp` still requires CQP.

## CQP Queries

For many routes, Korp uses Corpus Workbench's CQP query language. For details about the query syntax, see the [CQP Query
Language Tutorial](http://cwb.sourceforge.net/files/CQP_Tutorial.pdf).
"""

_CONTACT = {
    "name": "Språkbanken",
    "url": "https://sprakbanken.se/en",
    "email": "sb-info@svenska.gu.se",
}

_LICENSE = {
    "name": "MIT License",
    "identifier": "MIT",
    "url": "https://opensource.org/licenses/MIT",
}


def _apply_settings_override(config_override: dict[str, Any] | None) -> bool:
    """Apply config overrides to the global settings object.

    If `TESTING` is set to `True` in the overrides, disables plugins unless explicitly specified.

    Returns:
        Whether this app run should be considered test mode.
    """
    if not config_override:
        return False

    testing = bool(config_override.get("TESTING", False))
    settings_overrides: dict[str, Any] = {}

    for config_key, value in config_override.items():
        if config_key not in Settings.model_fields:
            # Warn about unknown config keys
            logger.warning("Unknown config key in override: %s", config_key)
            continue
        settings_overrides[config_key] = value

    if testing and "PLUGINS" not in settings_overrides:
        settings_overrides["PLUGINS"] = []
        settings_overrides.setdefault("PLUGINS_CONFIG", {})

    if not settings_overrides:
        return testing

    merged = settings.model_dump()
    merged.update(settings_overrides)
    validated = Settings(**merged)
    for key, value in validated.model_dump().items():
        setattr(settings, key, value)

    return testing


def _get_required_cwb_settings() -> tuple[Path, Path, Path]:
    """Get required CWB settings and raise an error if any are missing.

    Returns:
        A tuple with CQP executable path, cwb-scan-corpus executable path, and CWB registry path.

    Raises:
        RuntimeError: If any required CWB settings are missing.
    """
    executable = settings.CQP_EXECUTABLE
    scan_executable = settings.CWB_SCAN_EXECUTABLE
    registry = settings.CWB_REGISTRY

    if executable is None or scan_executable is None or registry is None:
        missing = [
            name
            for name, val in [
                ("CQP_EXECUTABLE", executable),
                ("CWB_SCAN_EXECUTABLE", scan_executable),
                ("CWB_REGISTRY", registry),
            ]
            if val is None
        ]
        raise RuntimeError(f"Missing required settings: {', '.join(missing)}")

    return executable, scan_executable, registry


def _check_cqp_version(cwb: CWB) -> None:
    """Check that the version of CQP is at least `cqp.MIN_CQP_VERSION`.

    Older versions do not support the CQP options with which Korp parses concordance lines, so every concordance search
    would fail.

    Errors in running CQP propagate from `CWB.get_cqp_version`.

    Args:
        cwb: The CWB interface, with the CQP executable to check.

    Raises:
        RuntimeError: If CQP reports an older version or no version in the expected form.
    """
    version = cwb.get_cqp_version()
    if version is None or version < cqp.MIN_CQP_VERSION:
        min_version = ".".join(str(part) for part in cqp.MIN_CQP_VERSION)
        found = ".".join(str(part) for part in version) if version else "an unknown version"
        raise RuntimeError(f"Korp requires CQP {min_version} or newer, but {cwb.executable} is {found}")


def create_app(config_override: dict[str, Any] | None = None) -> FastAPI:
    """Create and configure a FastAPI app instance.

    Args:
        config_override: Optional mapping of settings overrides using `Settings` field names.

    Returns:
        A configured FastAPI app instance.

    Raises:
        ImportError: If a plugin specified in the settings cannot be imported.
        TypeError: If a plugin exports an invalid authorizer class.
        RuntimeError: If more than one plugin exports an authorizer class.
    """
    testing = _apply_settings_override(config_override)
    cqp_executable, cwb_scan_executable, cwb_registry = _get_required_cwb_settings()
    plugin_names = tuple(settings.PLUGINS)
    plugin_configs = MappingProxyType(
        {name: freeze_config(settings.PLUGINS_CONFIG[name]) for name in plugin_names if name in settings.PLUGINS_CONFIG}
    )
    authorizer_config: PluginConfig = EMPTY_CONFIG

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        """Initialize and finalize resources for the app lifespan."""
        try:
            handler.enforce_ctx_dependency(app)
            app.state.cwb = CWB(
                executable=cqp_executable,
                scan_executable=cwb_scan_executable,
                registry=cwb_registry,
                locale=settings.LC_COLLATE,
                encoding=settings.CQP_ENCODING,
            )
            _check_cqp_version(app.state.cwb)

            app.state.db.init(settings)

            await app.state.memcached.init(settings.MEMCACHED_SERVER)
            app.state.cache_enabled = (
                app.state.memcached.active and settings.CACHE_DIR and Path(settings.CACHE_DIR).is_dir()
            )
            if settings.CACHE_DIR and not Path(settings.CACHE_DIR).is_dir():
                logger.warning(
                    "Cache directory %s does not exist or is not a directory. Caching will be disabled.",
                    settings.CACHE_DIR,
                )
            if app.state.cache_enabled:
                logger.info("Caching is enabled.")
                await caching.setup_cache(app.state.memcached)
            else:
                logger.info("Caching is disabled.")

            app.state.rate_limiter = None
            if settings.RATE_LIMIT_ENABLED:
                storage_uri = resolve_rate_limit_storage_uri(settings)
                if storage_uri:
                    try:
                        app.state.rate_limiter = await RequestRateLimiter.create(
                            storage_uri,
                            headers_mode=settings.RATE_LIMIT_HEADERS,
                        )
                        logger.info("Rate limiting is enabled.")
                    except Exception:
                        logger.warning(
                            "Rate limiting is enabled but the storage backend is unavailable. "
                            "Rate limiting will be disabled.",
                            exc_info=True,
                        )
                else:
                    logger.warning(
                        "Rate limiting is enabled but no storage is configured "
                        "(set RATE_LIMIT_STORAGE_URI or MEMCACHED_SERVER). Rate limiting will be disabled."
                    )
            else:
                logger.info("Rate limiting is disabled.")

            authorizer_class = getattr(app.state, "authorizer_class", None)
            if authorizer_class:
                app.state.authorizer = authorizer_class(app.state.cwb, app.state.memcached, authorizer_config)
            else:
                app.state.authorizer = None
            yield
        finally:
            # Clean up resources on shutdown or if initialization fails
            app.state.authorizer = None
            if app.state.rate_limiter is not None:
                await app.state.rate_limiter.close()
                app.state.rate_limiter = None
            await app.state.memcached.close()
            await app.state.db.close()

    app = FastAPI(
        title="Korp Backend",
        summary="API backend for Korp, a corpus query system.",
        description=_DESCRIPTION,
        version=importlib.metadata.version("korp-backend"),
        lifespan=lifespan,
        openapi_tags=_OPENAPI_TAGS,
        contact=_CONTACT,
        license_info=_LICENSE,
        servers=settings.SERVERS,
        root_path=settings.ROOT_PATH,
    )

    app.state.db = MySQL()
    app.state.memcached = Memcached()
    app.state.testing = testing
    app.state.rate_limiter = None
    handler.install_error_handlers(app)

    # Enable CORS, with support for credentials and an Access-Control-Max-Age (for preflight requests)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ALLOW_ORIGINS,
        allow_origin_regex=settings.CORS_ALLOW_ORIGIN_REGEX,
        allow_credentials=settings.CORS_ALLOW_CREDENTIALS,
        allow_methods=settings.CORS_ALLOW_METHODS,
        allow_headers=settings.CORS_ALLOW_HEADERS,
        max_age=settings.HTTP_CACHE_MAXAGE * 3600,
    )

    # Save original OpenAPI method
    original_openapi = app.openapi

    def customize_openapi_response() -> dict[str, Any]:
        """Customize the OpenAPI schema response.

        This puts common response properties at the end of response schemas and removes auto-generated titles from
        parameters.

        Returns:
            The customized OpenAPI schema.
        """
        if app.openapi_schema is not None:
            return app.openapi_schema
        schema = original_openapi()
        _register_stream_event_schemas(schema)

        # Add 429 response documentation for rate-limited routes
        if settings.RATE_LIMIT_ENABLED:
            from korp.api.schemas import ErrorResponse  # ruff: ignore[import-outside-top-level]

            for route_context in handler.iter_api_route_contexts(app):
                route = route_context.original_route
                assert isinstance(route, APIRoute)
                assert route.methods is not None
                path = route_context.path_format
                assert path is not None
                if not route_context.include_in_schema:
                    continue
                if not getattr(route.endpoint, "_korp_rate_limit", False):
                    continue
                limit = resolve_rate_limit(path, settings=settings)
                if limit is None:
                    continue
                for method in route.methods:
                    operation = schema.get("paths", {}).get(path, {}).get(method.lower())
                    if operation is None:
                        continue
                    operation["responses"].setdefault(
                        "429",
                        {
                            "description": f"Configured rate limit exceeded ({limit}).",
                            "content": {"application/json": {"schema": ErrorResponse.model_json_schema()}},
                            "headers": {
                                "Retry-After": {
                                    "description": "Seconds to wait before retrying.",
                                    "schema": {"type": "integer", "minimum": 0},
                                },
                            },
                        },
                    )

        # Let the configured authorization plugin describe how API clients supply credentials.
        authorizer_class = getattr(app.state, "authorizer_class", None)
        security = authorizer_class.openapi_security(authorizer_config) if authorizer_class is not None else None
        if security is not None:
            security_schemes, security_requirements = security
            schema.setdefault("components", {}).setdefault("securitySchemes", {}).update(security_schemes)
            # Add security requirements to all operations that have a 403 response.
            for path_item in schema.get("paths", {}).values():
                for operation in path_item.values():
                    if not isinstance(operation, dict) or "403" not in operation.get("responses", {}):
                        continue
                    # The added {} indicates that security is optional.
                    operation["security"] = [{}, *security_requirements]

        # Reorder response properties
        common_keys = ("elapsed", "debug", "error", "traceback")
        comps = schema.get("components", {}).get("schemas", {})
        for s in comps.values():
            props = s.get("properties")
            if not props:
                continue
            # Keep original order for non-common, then append common keys in the order defined in common_keys
            new_props = {k: v for k, v in props.items() if k not in common_keys}
            for k in common_keys:
                if k in props:
                    new_props[k] = props[k]
            s["properties"] = new_props

        # Remove auto-generated titles from parameters and set serialization for array parameters in GET requests.
        for path_item in schema.get("paths", {}).values():
            for method, operation in path_item.items():
                if not isinstance(operation, dict):
                    continue
                for parameter in operation.get("parameters", []):
                    if isinstance(parameter, dict):
                        parameter.get("schema", {}).pop("title", None)
                        parameter_schema = parameter.get("schema", {})
                        schema_options = [parameter_schema, *parameter_schema.get("anyOf", [])]
                        if method == "get" and any(option.get("type") == "array" for option in schema_options):
                            parameter["style"] = "form"
                            # Move "explode" from schema to parameter level, where it belongs, and default to `False`
                            # (comma-delimited instead of repeated parameters) if not specified.
                            parameter["explode"] = parameter_schema.pop("explode", False)

        # Reorder routes according to _API_DOCUMENTATION_STRUCTURE
        routes_order = [r for t in _API_DOCUMENTATION_STRUCTURE for r in t.get("routes", [])]
        new_paths = {}
        for route in routes_order:
            if route in schema["paths"]:  # Skip optional routes that are not present in this app instance
                new_paths[route] = schema["paths"][route]
        for route, path_item in schema["paths"].items():
            if route not in new_paths:
                new_paths[route] = path_item
        schema["paths"] = new_paths

        app.openapi_schema = schema
        return schema

    app.openapi = customize_openapi_response

    for router in routers:
        app.include_router(router)

    # Load plugins
    app.state.plugin_configs = plugin_configs
    app.state.query_translators = {}
    authorizer_class: type[auth.Authorizer] | None = None
    authorizer_plugin: str | None = None
    for plugin in plugin_names:
        try:
            module = importlib.import_module(plugin)
        except ImportError:
            logger.warning("Failed to import plugin %s", plugin)
            raise
        # Find all routers defined in plugin module and register them
        for name in dir(module):
            value = getattr(module, name)
            if isinstance(value, APIRouter):
                app.include_router(value)

        config = plugin_configs.get(plugin, EMPTY_CONFIG)
        if hasattr(module, "QUERY_TRANSLATOR_FACTORY"):
            query_translation.register_provider(
                app.state.query_translators,
                module.QUERY_TRANSLATOR_FACTORY,
                config,
            )

        # If the plugin has a setup() function, call it with the app instance and the plugin's config.
        if (setup := getattr(module, "setup", None)) is not None:
            setup(app, config)

        if (plugin_authorizer := getattr(module, "AUTHORIZER_CLASS", None)) is None:
            continue
        if not inspect.isclass(plugin_authorizer) or not issubclass(plugin_authorizer, auth.Authorizer):
            raise TypeError(
                f"Plugin {plugin} exports AUTHORIZER_CLASS={plugin_authorizer!r}, "
                "but it is not a subclass of Authorizer."
            )
        if authorizer_class is not None:
            raise RuntimeError(
                "Multiple auth plugins export AUTHORIZER_CLASS: "
                f"{authorizer_plugin} and {plugin}. Configure only one authorizer plugin."
            )
        authorizer_class = plugin_authorizer
        authorizer_plugin = plugin
        authorizer_config = config

    if app.state.query_translators:
        app.include_router(query_routes.translation_router)

    app.state.authorizer_class = authorizer_class
    app.state.authorizer = None
    # Setup hooks can inspect OpenAPI before all plugin routes and auth metadata are registered, so we need to reset the
    # OpenAPI schema cache to ensure it is regenerated with all plugin routes and auth metadata.
    app.openapi_schema = None

    return app
