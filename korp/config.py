"""Configuration settings for Korp backend.

These settings can be overridden by environment variables or by creating a .env file in the directory where you start
the server.
"""

import re
from pathlib import Path
from types import UnionType
from typing import Any, Literal, get_args, get_origin

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_CORS_ORIGIN_REGEX_MATCH_ALL_EXAMPLES = (
    "https://example.com",
    "http://localhost:5173",
    "https://sub.example.org:8443",
    "null",
)


def _is_obvious_cors_origin_match_all_regex(pattern: str) -> bool:
    """Return whether a CORS origin regex is an obvious match-all pattern."""
    pattern = pattern.strip()
    if not pattern:
        return False

    compiled = re.compile(pattern)
    return all(compiled.fullmatch(origin) for origin in _CORS_ORIGIN_REGEX_MATCH_ALL_EXAMPLES)


class Settings(BaseSettings):
    """Configuration settings for Korp backend."""

    # Host and port for the WSGI server
    WSGI_HOST: str = "0.0.0.0"
    WSGI_PORT: int = 8000

    # URL path prefix when the application is served below the domain root (e.g. "/korp")
    ROOT_PATH: str = ""

    # Server instances used in API documentation
    # E.g. [{"url": "http://localhost:8000", "description": "Local development server"}]
    SERVERS: list[dict[str, str]] = []

    # The absolute path to the CQP binaries (required)
    CQP_EXECUTABLE: Path | None = None
    CWB_SCAN_EXECUTABLE: Path | None = None

    # The absolute path to the CWB registry files (required)
    CWB_REGISTRY: Path | None = None

    # The default encoding for the cqp binary
    CQP_ENCODING: str = "UTF-8"

    # Locale to use when sorting
    LC_COLLATE: str = "sv_SE.UTF-8"

    # The maximum number of search results that can be returned per query (0 = no limit)
    MAX_KWIC_ROWS: int = 0

    # Default for sort_corpora in concordances (/concordance): whether results follow the sorted order of the corpora
    # (True) or their order in the request (False)
    CONCORDANCE_SORT_CORPORA_DEFAULT: bool = True

    # Suffix to remove from selected statistics attributes. Matches one suffix at a time.
    STRIP_SUFFIX_PATTERN: str = r":-?[0-9]+(?:\.[0-9]+)?$"

    # Number of threads to use during parallel processing
    PARALLEL_THREADS: int = 3

    # Database host and port
    DB_HOST: str = "0.0.0.0"
    DB_PORT: int = 3306

    # Database name
    DB_NAME: str = ""

    # Database character set (use "utf8mb4" for full Unicode)
    DB_CHARSET: str = "utf8"

    # Dependency relations table prefix
    DB_DEPENDENCY_RELATIONS_TABLE_PREFIX: str = "relations"

    # Lexeme counts table name
    DB_LEXEME_COUNTS_TABLE: str = "lexeme_counts"

    # Username and password for database access
    DB_USER: str = ""
    DB_PASSWORD: str = ""

    # Database connection timeout in seconds
    DB_CONNECT_TIMEOUT: int = 10

    # Database read timeout in seconds
    DB_READ_TIMEOUT: int = 60

    # Time to wait for a connection from the database connection pool before raising an error (in seconds)
    DB_POOL_TIMEOUT: int = 30

    # Log database queries that take longer than this many seconds to execute (0 = disable)
    DB_SLOW_QUERY_SECONDS: float = 30.0

    # Max length of SQL statements in logs (0 = no limit)
    DB_LOG_SQL_MAX_LENGTH: int = 300

    # HTTP Cache-Control header max-age value (in hours)
    HTTP_CACHE_MAXAGE: int = 1

    # CORS configuration for browser clients. Keep empty to disable cross-origin browser access.
    CORS_ALLOW_ORIGINS: list[str] = []

    # Optional regex for matching allowed origins. Can be used instead of explicit CORS_ALLOW_ORIGINS entries.
    CORS_ALLOW_ORIGIN_REGEX: str | None = None

    # If True, browsers may send credentials (cookies/authorization headers) in cross-origin requests
    CORS_ALLOW_CREDENTIALS: bool = False

    # Allowed methods and headers for CORS preflight handling
    CORS_ALLOW_METHODS: list[str] = ["*"]
    CORS_ALLOW_HEADERS: list[str] = ["*"]

    # Log requests that take longer than this many seconds to complete (0 = disable)
    REQUEST_SLOW_LOG_SECONDS: float = 0.0

    # If REQUEST_SLOW_LOG_SECONDS is enabled, keep logging the request at this interval until it completes
    REQUEST_STUCK_LOG_INTERVAL_SECONDS: float = 60.0

    # Allow tracebacks in error responses when the request also has debug=true
    ERROR_TRACEBACKS_ENABLED: bool = False

    # Allow public access to unfiltered yearly token distributions for all corpora (including protected ones) using the
    # default matching strategy.
    PUBLIC_YEARLY_TOKEN_DISTRIBUTION: bool = False

    # Minimum number of rows for timespan calculation to use a separate process (0 = always use thread)
    TIMESPAN_PROCESS_THRESHOLD_ROWS: int = 100_000

    # Maximum number of newly fetched timespan rows for per-corpus cache writes (0 = unlimited)
    TIMESPAN_CACHE_MAX_ROWS: int = 50_000

    # Log timespan calculation phases if total duration exceeds this threshold (in seconds, 0 = disable)
    TIMESPAN_PHASE_LOG_SECONDS: float = 0.0

    # Cache path (optional). Script must have read and write access.
    CACHE_DIR: Path | None = None

    # Allow requests to bypass server caching with cache=false (for development and troubleshooting)
    ALLOW_CACHE_BYPASS: bool = False

    # Disk cache lifespan in minutes
    CACHE_LIFESPAN: int = 20

    # Memcached server IP address and port. Sockets are not supported.
    MEMCACHED_SERVER: str | None = None

    # Enable route-specific rate limiting
    RATE_LIMIT_ENABLED: bool = False

    # Optional explicit storage URI for rate limiting. If unset and rate limiting is enabled, MEMCACHED_SERVER is used.
    RATE_LIMIT_STORAGE_URI: str | None = None

    # When to include rate limit headers in responses (`none`, `on_reject`, `always`)
    RATE_LIMIT_HEADERS: Literal["none", "on_reject", "always"] = "on_reject"

    # Default rate limit applied to all `@api_handler` routes unless `rate_limit=False`. Uses `limits` syntax, e.g.
    # "10/minute" or "1/second;60/minute". Empty string means no limit.
    RATE_LIMIT_DEFAULT: str = ""

    # Per-route rate limit overrides, keyed by route path (e.g. {"query": "30/minute"}). Overrides
    # RATE_LIMIT_DEFAULT for matched routes. Empty value disables the rate limit for that route. Paths are matched
    # with or without leading slash.
    RATE_LIMITS: dict[str, str] = {}

    # Max number of rows from the frequency command to cache
    CACHE_MAX_STATS: int = 50

    # Max size in bytes per cached concordance result (0 = no limit)
    CACHE_MAX_CONCORDANCE_CACHE_SIZE: int = 0

    # Corpus configuration directory
    CORPUS_CONFIG_DIR: Path | None = None

    # Set to True to enable "lab mode", potentially enabling experimental features and access to lab-only corpora
    LAB_MODE: bool = False

    # Plugins to load
    PLUGINS: list = []

    # Plugin configuration keyed by module name
    PLUGINS_CONFIG: dict[str, dict[str, Any]] = {}

    # This is set to True automatically when the app is run in test mode, and can be used by plugins and other code to
    # conditionally enable test-specific behavior. It is not intended to be set manually.
    TESTING: bool = False

    # Override default settings with settings from .env file
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", env_nested_delimiter="__", env_parse_none_str="null"
    )

    @field_validator("STRIP_SUFFIX_PATTERN")
    @classmethod
    def _validate_strip_suffix_pattern(cls, pattern: str) -> str:
        """Validate the configured statistics suffix regex.

        Returns:
            The validated regex string.

        Raises:
            ValueError: If the regex is malformed.
        """
        try:
            re.compile(pattern)
        except re.error as exc:
            raise ValueError(f"Invalid STRIP_SUFFIX_PATTERN: {exc}") from exc
        return pattern

    @field_validator("PLUGINS_CONFIG")
    @classmethod
    def _validate_plugins_config(cls, config: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        """Reject unsupported corpus protection configuration.

        Returns:
            The validated plugin configuration.

        Raises:
            ValueError: If the old protected-corpus file is configured.
        """
        auth_config = config.get("plugins.auth", {})
        if auth_config.get("PROTECTED_FILE"):
            msg = (
                "PROTECTED_FILE is no longer supported. Add 'Protected: true' to the CWB .info file of every "
                "corpus listed in the old protected file, invalidate cached corpus metadata, and then remove "
                "PROTECTED_FILE from PLUGINS_CONFIG['plugins.auth']. Removing the setting alone does not "
                "protect those corpora."
            )
            raise ValueError(msg)
        return config

    @model_validator(mode="after")
    def _expand_paths(self) -> "Settings":
        """Expand `~` in all Path fields.

        Returns:
            The settings instance with expanded paths.
        """
        for name, field_info in type(self).model_fields.items():
            annotation = field_info.annotation
            # Match both `Path` and `Path | None`
            types = get_args(annotation) if get_origin(annotation) is UnionType else (annotation,)
            if Path in types:
                value = getattr(self, name)
                if isinstance(value, Path):
                    setattr(self, name, value.expanduser())
        return self

    @model_validator(mode="after")
    def _validate_cors_settings(self) -> "Settings":
        """Validate CORS settings to avoid unsafe combinations.

        Returns:
            The validated settings instance.

        Raises:
            ValueError: If wildcard origins are combined with credentials.
        """
        if not self.CORS_ALLOW_CREDENTIALS:
            return self

        if "*" in self.CORS_ALLOW_ORIGINS:
            msg = "CORS_ALLOW_ORIGINS cannot contain '*' when CORS_ALLOW_CREDENTIALS is true"
            raise ValueError(msg)

        if self.CORS_ALLOW_ORIGIN_REGEX and _is_obvious_cors_origin_match_all_regex(self.CORS_ALLOW_ORIGIN_REGEX):
            msg = "CORS_ALLOW_ORIGIN_REGEX cannot match all origins when CORS_ALLOW_CREDENTIALS is true"
            raise ValueError(msg)

        return self


settings = Settings()
