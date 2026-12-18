# Changelog

## [Unreleased]

Version 9 is a breaking rewrite of the backend and its HTTP API.

### Added

- Rebuilt the application as an ASGI service using FastAPI.
- Added strict JSON request bodies to data-retrieval routes. Short requests can still use GET query parameters; POST is
  available for corpus lists, CQP queries, and other inputs that may exceed URL limits.
- Added typed response contracts for every core route and typed NDJSON event contracts for streamed responses.
- Added `/health` for lightweight service health checks.
- Added `/dependency-relations/time` and `/dependency-relations/time/sentences` for time-sliced dependency-relation
  statistics and their example sentences.
- Added optional per-route rate limiting, including `429` responses and configurable rate-limit headers.
- Added configurable CORS support and `ROOT_PATH` support for deployments below a URL prefix.
- Added authorization-aware OpenAPI security schemes for corpus-protected operations.
- Added HTTP client-cache policies. Anonymous responses can be public; authorization plugins can opt into private
  credential-varying caches; unsafe, debug, streamed, and administrative responses use `no-store`.
- Added request and database slow-operation logging, database connection/read/pool timeouts, and configurable error
  traceback exposure.
- Added extensive unit, contract, plugin, and functional tests (thanks to @janiemi for the original test contribution).
- Added `exclude_undefined_corpora` to `/info`, to leave out corpora that have a registry file but whose data Corpus
  Workbench cannot read, and `report_undefined_corpora` to `/corpora/info`, to list undefined corpora in
  `undefined_corpora` instead of returning an error.
- Added a plugin for Matomo analytics.
- Added support for query translation plugins. See
  [docs/query-translation-plugins.md](docs/query-translation-plugins.md) for details.
- Added `ALLOW_CACHE_BYPASS` (default `false`) to control whether requests can bypass server caching with `cache=false`.
- Added `sort_corpora` to `/concordance` and `CONCORDANCE_SORT_CORPORA_DEFAULT` (default `true`), so that concordances
  can follow the order of the corpora in the request instead of their sorted order.
- Added combined context values such as `3 line/1 sentence`, whose context parts separated by `/` give the context
  within all of them, to `default_context`, `context`, `left_context` and `right_context` of `/concordance` and
  `/concordance/sample`, and to `default_context` of `/dependency-relations/sentences` and
  `/dependency-relations/time/sentences`.

### Changed

- Concordance tokens keep `word` at the top level and return other positional annotations in an `attributes` object,
  separate from inline structural spans in `structs`.
- Dropped support for Python versions older than 3.11 and moved packaging and dependency management to `pyproject.toml`
  and `uv`.
- Replaced Flask, gevent, and the WSGI entrypoint with FastAPI and a native ASGI deployment. Production installations
  use Gunicorn's ASGI worker; development uses the FastAPI CLI.
- Replaced synchronous `mysqlclient` access with async SQLAlchemy and `asyncmy`, and replaced `pymemcache` with
  `aiomcache`.
- Configuration now uses Pydantic settings loaded from environment variables or `.env`, rather than
  `instance/config.py`.
- Renamed database settings from `DBHOST`, `DBPORT`, `DBNAME`, `DBUSER`, and `DBPASSWORD` to `DB_HOST`, `DB_PORT`,
  `DB_NAME`, `DB_USER`, and `DB_PASSWORD`, and added `DB_CHARSET`.
- Renamed `DBWPTABLE` to `DB_DEPENDENCY_RELATIONS_TABLE_PREFIX`, replaced the hard-coded `lemgram_index` table with the
  configurable `DB_LEXEME_COUNTS_TABLE` (default `lexeme_counts`), and renamed `CACHE_MAX_QUERY_DATA` to
  `CACHE_MAX_CONCORDANCE_CACHE_SIZE`.
- Memcached configuration now accepts a host and port, not a Unix socket. Caching is active only when Memcached is
  configured and `CACHE_DIR` exists.
- Plugins now export FastAPI `APIRouter` instances. An authorization plugin may additionally export one
  `AUTHORIZER_CLASS`; plugin configuration is provided through `PLUGINS_CONFIG` in environment variables or `.env`.
- Route and parameter names now use descriptive kebab-case/plural vocabulary. The main mappings are `/query` to
  `/concordance`, `/count*` to `/frequencies*`, `/timespan` to `/token-distribution`, `/loglike` to `/log-likelihood`,
  `/lemgram_count` to `/lexeme-counts`, `/attr_values` to `/attribute-values`, `/corpus_*` to `/corpora/*`, and the
  `/relations*` family to `/dependency-relations*`.
- Numbered `cqp1`/`cqp2` and `subcqp0`/`subcqp1` inputs are replaced by repeated `cqp` and `subcqp` query parameters, or
  ordered JSON arrays in POST bodies.
- Replaced `in_order` with the opt-in `free_order` flag on concordance and optimizer routes.
  `in_order=false` becomes `free_order=true`; ordered searches remain the default (`free_order=false`).
- Pagination uses `offset` plus a row count in `limit`, rather than inclusive `start` and `end`. `/frequencies` and
  `/frequencies/corpus` default to `limit=25`; dependency relations and log-likelihood default to `max_results=15`.
  These routes accept `0` for unlimited results.
- `incremental` is replaced by `stream`. `stream=true` returns `application/x-ndjson` events (`progress`, `result`,
  `error`, `keepalive`, and `complete`) rather than incrementally assembling one JSON document.
- Ordinary responses are buffered without whitespace keepalives. Failures use their HTTP 4xx/5xx status and one Problem
  Details-style JSON shape with stable error codes; only errors after an NDJSON stream starts remain HTTP 200 stream
  events.
- Request validation is stricter: unknown parameters and JSON fields are rejected, and JSON collection fields must be
  arrays.
- Corpus IDs are lowercase throughout responses, configuration, authorization, and cache keys.
- Removed JSONP output and the legacy `callback` and `encoding` controls; responses are UTF-8 JSON or NDJSON.
- Common response timing is now `elapsed` instead of `time`, and optional debug output is `debug` instead of `DEBUG`.
- Concordance responses use `total_hits`, `hits_by_corpus`, `pagination_state`, and the `matches` field is now always an
  array.
- `/frequencies` returns a `results` array with the main query followed by subqueries; `/frequencies/corpus` returns
  one `result` object. Each result contains rows organized by grouped value, with combined and sparse per-corpus
  frequencies. Rows always sort by combined absolute frequency descending, then grouped value, before pagination.
  Combined and per-corpus metadata contain full unsliced `sums` and `total_rows`. `include_combined` and
  `include_per_corpus` select those fields in both rows and metadata. All grouped attribute values are arrays.
- Renamed statistics `strip_pointer` to `strip_suffix`. Selected attributes now lose suffixes matched by the
  server's configurable `STRIP_SUFFIX_PATTERN`; the default handles integers, floats, and their combination.
- Time-based responses use typed period arrays with inclusive ISO 8601 `start`/`end` boundaries instead of dynamic
  period keys. Undated material uses `{ "dated": false, ... }`.
- Corpus metadata uses `positional`, `structural`, and `alignment` instead of the old single letter abbreviations; known
  CWB metadata is typed and snake_case, while installation-specific keys are preserved in `additional`.
- Log-likelihood results are row objects containing `value`, `score`, `set1`, and `set2`, rather than four parallel
  maps.
- Dependency relation fields use descriptive names (`relation`, `dependent`, `dependent_pos`, `dependent_extra`, and
  `sources`).
- Attribute-value responses always include every requested attribute.
- Cache refresh moved from `GET|POST /cache` to `POST /admin/cache/refresh` and now reports whether server-side caching
  is enabled.
- `/concordance` returns `hits_by_corpus` in the order of `corpus_order`.
- Dropped support for Corpus Workbench versions older than 3.4.25, as concordance searches use the CQP options
  `AttributeSeparator`, `TokenSeparator` and `StructureDelimiter`. The backend does not start with an older CQP.
- Attribute values may not contain the control characters STX, ETX, GS, RS and US (U+0002, U+0003 and U+001D–U+001F),
  as concordance searches use them as separators in the output of CQP; concordance rows with them may be left out or
  parsed incorrectly. `cwb-encode -C` replaces such characters with `?`.

### Fixed

- Fixed free-order concordance queries returning results beyond the requested page.
- Fixed chained `/concordance` queries returning hits from an earlier query when a later query referenced a missing
  search attribute. The affected corpus now contributes zero hits.
- Fixed log-likelihood grouping by multiple positional or structural attributes.
- Fixed unannotated tokens disappearing from statistics when splitting by structural attributes.
- Fixed a registry file that Corpus Workbench cannot parse making every CQP request fail.
- Fixed `/info` failing with the `plugins.auth` and `plugins.auth_jwt` authorization plugins when the registry contains
  a corpus whose data Corpus Workbench cannot read. Such corpora are now listed as protected.
- Fixed `/concordance`, `/concordance/sample`, `/dependency-relations/sentences` and
  `/dependency-relations/time/sentences` failing when `attributes` names a corpus aligned with a queried corpus
  without the request pairing them as `BASE|ALIGNED`. Its aligned rows are now left out.
- Fixed the aligned part of a concordance row that could not be parsed being added to the previous row, or making the
  search fail if there was none.
- Fixed the corpus words `---:::` and `:::---` being left out of concordance rows and moving the match.
- Fixed concordance rows getting 25 characters of context, with partial words at their edges, when the corpus lacks
  the context unit. The next context part whose unit the corpus has is now used instead, or else `10 words`.
- Fixed concordance rows being left out or parsed incorrectly when attribute values contain spaces, `/`, `<` or `>`.

### Removed

- Removed `/struct_values`; use `/attribute-values` with the `attributes` parameter.
- Removed support for character-based contexts, such as `20 chars`, in `default_context`, `context`, `left_context`
  and `right_context` of `/concordance` and `/concordance/sample`, and in `default_context` of
  `/dependency-relations/sentences` and `/dependency-relations/time/sentences`, as CQP cuts such contexts in the
  middle of words. They now return a 422 error.
- Removed the `/` alias for `/info`.
- Removed form-encoded POST requests. POST operations now accept strict `application/json` bodies.

## [8.3.1] - 2026-11-18

### Changed

- Corpus IDs and attribute names in parameters no longer accept non-ASCII characters.
- `/lemgram_count` now requires the `corpus` parameter to be specified.
- `/timespan` now returns empty results for unauthorized corpora.

## [8.3.0] - 2026-11-04

### Changed

- The `plugins.auth` authorization plugin now reads corpus protection from `Protected: true` in CWB `.info` files
  instead of `PROTECTED_FILE`. Migrate every corpus listed in the old file and invalidate cached corpus metadata before
  removing the setting. See the README for upgrade instructions.

### Fixed

- Fixed CQP injection vulnerabilities that could allow attackers to execute arbitrary commands with the permissions of
  the backend process.
- Added a check for structural attributes containing tab characters.
- Fixed frequency calculations using `relative_to_struct`, including multi-token queries.

## [8.2.0] - 2024-05-16

### Added

- Rudimentary plugin system added (will probably be replaced by something better in the future).
- Added support for authorization plugins.
- Improved caching for `/count`.
- Now aborts searches if client disconnects.
- Added `CACHE_MAX_QUERY_DATA` config variable, setting an optional max size per cached query data file.

### Changed

- Code was refactored into more manageable pieces.
- Now prevents `/corpus_config` timeout.
- Switched to using `pymemcache` instead of `pylibmc`.
- Speeded up loading of YAML config files.
- Optimized word picture SQL query. Now much faster!

### Fixed

- Fixed crashes during cache cleaning.
- Fixed longstanding bug in timespan caching.
- Fixed crash when there are no corpus config files.
- Fixed crash when trying to access non-existent mode in corpus_config.
- Fixed crash when using semicolons at the end of CQP queries.
- Fixed bug in `/count`, where a pipe would be returned for unannotated tokens when `top` was used.
- Fixed caching bug in `/count` leading to wrong relative total.

## [8.1.0] - 2022-09-14

### Added

- Added `/corpus_config` endpoint, for serving corpus configuration used by the Korp frontend.
- Added `per_corpus` and `combined` parameters to `/count_time`.
- Added more information about word picture data to readme.

### Fixed

- Fixed some crashes related to caching.
- Fix bug in `/count_time` when no corpora are within date range.
- Made cache invalidation more reliable.

## [8.0.0] - 2019-09-05

### Added

- Added OpenAPI specification.

### Changed

- `/info` has been split into two endpoints: `/info` and `/corpus_info`.
- New improved `/count` format.
- `/loglike` parameters `group_by` and `group_by_struct` are now optional.
- Removed backward compatible parameters for all endpoints.
- Better representation of structural attributes on token level in `/query`.

[8.2.0]: https://github.com/spraakbanken/korp-backend/releases/tag/v8.2.0
