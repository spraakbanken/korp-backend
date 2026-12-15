"""Example authorization plugin using the generic protection helpers.

Enable and configure in `.env`:

PLUGINS = ["plugins.example_auth"]
PLUGINS_CONFIG = '{
  "plugins.example_auth": {
    "protected_corpora": ["corpus1", "corpus2"],
    "protection_details": {
      "corpus1": {
        "license": "restricted"
      }
    },
    "required_header": "X-Authorized-Corpora"
  }
}'

The header specified in `required_header` should contain a comma-separated list of corpora the caller may access (for
demo purposes only).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import TYPE_CHECKING

from korp import auth, utils
from korp.dependencies import AuthContext
from korp.plugin import EMPTY_CONFIG, PluginConfig, copy_config
from plugins import protection_cwb

if TYPE_CHECKING:
    from korp.cwb import CWB
    from korp.memcached import Memcached

_DEFAULT_REQUIRED_HEADER = "X-Authorized-Corpora"


class ExampleAuth(auth.Authorizer):
    """Example Authorizer showing a non-CWB protection source.

    Protection metadata is loaded from plugin config, while corpus listing still comes from CWB. Authorization is based
    on a request header containing allowed corpora.
    """

    def __init__(self, cwb: CWB, cache: Memcached, config: PluginConfig = EMPTY_CONFIG) -> None:
        """Resolve this app's protection metadata and credential header."""
        super().__init__(cwb, cache, config)
        self.required_header: str = config.get("required_header", _DEFAULT_REQUIRED_HEADER)
        self.protected_corpora = {utils.normalize_corpus_id(corpus) for corpus in config.get("protected_corpora", ())}
        raw_details = config.get("protection_details", {}) or {}
        self.details_by_corpus = {
            utils.normalize_corpus_id(corpus): details
            for corpus, details in raw_details.items()
            if isinstance(corpus, str) and isinstance(details, Mapping)
        }

        # This plugin derives protection metadata from config, so apps with different settings need distinct cache keys.
        protection = copy_config({"protected": sorted(self.protected_corpora), "details": self.details_by_corpus})
        config_digest = hashlib.sha256(json.dumps(protection, sort_keys=True).encode()).hexdigest()
        self._protection_cache_key_suffix += f":{config_digest}"

    @classmethod
    def openapi_security(cls, config: PluginConfig) -> tuple[dict[str, dict[str, str]], list[dict[str, list[str]]]]:
        """Document the configured corpus-access header consumed by this plugin.

        Returns:
            OpenAPI security schemes and operation requirements.
        """
        scheme_name = "corpusAccessHeader"
        return {
            scheme_name: {
                "type": "apiKey",
                "in": "header",
                "name": config.get("required_header", _DEFAULT_REQUIRED_HEADER),
            }
        }, [{scheme_name: []}]

    def cache_vary_headers(self) -> tuple[str, ...]:
        """Vary private cached responses by the configured access header.

        Returns:
            The credential header used by this plugin.
        """
        return (self.required_header,)

    async def _fetch_protection_info(
        self,
        corpora: list[str],
        auth_ctx: AuthContext,  # ruff: ignore[unused-method-argument]
    ) -> dict[str, auth.ProtectionInfo]:
        """Build protection metadata from plugin configuration.

        Returns:
            Protection metadata keyed by corpus.
        """
        result: dict[str, auth.ProtectionInfo] = {}
        for corpus in corpora:
            normalized_corpus = utils.normalize_corpus_id(corpus)
            result[corpus] = auth.ProtectionInfo(
                protected=normalized_corpus in self.protected_corpora,
                details=copy_config(self.details_by_corpus.get(normalized_corpus, {})),
            )
        return result

    async def get_protected_corpora(self, auth_ctx: AuthContext) -> list[str]:
        """Return all protected corpora.

        Returns:
            Lowercase corpus ids marked as protected.
        """
        corpora = protection_cwb.list_corpora(self.cwb)
        protection_info = await self._get_protection_info(corpora, auth_ctx)
        return [corpus for corpus in corpora if protection_info[corpus].protected]

    async def check_authorization(
        self, corpora: list[str], auth_ctx: AuthContext
    ) -> tuple[bool, list[str], str | None]:
        """Authorize requested corpora based on a request header.

        Returns:
            Authorization decision and list of unauthorized corpora.
        """
        protection_info = await self._get_protection_info(corpora, auth_ctx)
        protected_requested = [corpus for corpus in corpora if protection_info[corpus].protected]
        if not protected_requested:
            return True, [], None

        allowed = {
            utils.normalize_corpus_id(corpus)
            for corpus in auth_ctx.request.headers.get(self.required_header, "").split(",")
            if corpus.strip()
        }

        unauthorized = [corpus for corpus in protected_requested if corpus not in allowed]
        if unauthorized:
            return False, unauthorized, f"Missing access in {self.required_header} for: {', '.join(unauthorized)}"
        return True, [], None


AUTHORIZER_CLASS = ExampleAuth
