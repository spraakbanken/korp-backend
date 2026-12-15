"""Authentication and authorization using SB-auth.

This plugin implements a simple authentication mechanism using an external authentication server. It checks the user's
credentials against the authentication server and retrieves the list of corpora the user has access to.

To determine which corpora are protected, it checks the CWB info for each corpus. A corpus is considered protected if
it has the "Protected" key set to "true" in its CWB `.info` file.
"""

import base64
import hashlib
import json
import urllib.error
import urllib.parse
import urllib.request

from korp import auth, plugin, utils
from korp.dependencies import AuthContext, CtxDep
from korp.handler import api_handler
from korp.plugin import PluginConfig
from plugins import protection_cwb

router = plugin.Plugin("authenticate", __name__)


@router.get("/authenticate", response_model=None, operation_id="get_authenticate")
@api_handler(cache_headers=False)
def authenticate(ctx: CtxDep) -> dict:
    """Authenticate a user against an authentication server.

    Args:
        ctx: Request context.

    Returns:
        A dictionary containing the list of corpora the user has access to, or an empty dictionary if authentication
            fails.
    """
    auth_header = ctx.request.headers.get("Authorization")
    return _authenticate_from_auth_header(auth_header, router.config(ctx))


def _authenticate_from_auth_header(auth_header: str | None, config: PluginConfig) -> dict:
    """Authenticate from an Authorization header value.

    Args:
        auth_header: The value of the Authorization header.
        config: The settings for the SB-auth plugin.

    Returns:
        A dictionary containing the list of corpora the user has access to, or an empty dictionary if authentication
            fails.

    Raises:
        KorpAuthorizationError: If there is an error during authentication (e.g., contacting the authentication server).
    """
    auth_data = None
    if auth_header and auth_header.lower().startswith("basic "):
        try:
            encoded = auth_header.split(" ", 1)[1]
            decoded = base64.b64decode(encoded).decode("utf-8")
            username, password = decoded.split(":", 1)
            auth_data = {"username": username, "password": password}
        except Exception:
            auth_data = None

    if auth_data:
        postdata = {
            "username": auth_data["username"],
            "password": auth_data["password"],
            "checksum": hashlib.md5(
                bytes(auth_data["username"] + auth_data["password"] + config["AUTH_SECRET"], "utf-8")
            ).hexdigest(),
        }

        try:
            contents = (
                urllib.request.urlopen(config["AUTH_SERVER"], urllib.parse.urlencode(postdata).encode("utf-8"))
                .read()
                .decode("utf-8")
            )
            auth_response = json.loads(contents)
        except urllib.error.HTTPError:
            raise auth.KorpAuthorizationError("Could not contact authentication server.") from None
        except ValueError:
            raise auth.KorpAuthorizationError("Invalid response from authentication server.") from None
        except Exception:
            raise auth.KorpAuthorizationError("Unexpected error during authentication.") from None

        if auth_response["authenticated"]:
            permitted_resources = auth_response["permitted_resources"]
            result = {"corpora": []}
            if "corpora" in permitted_resources:
                for c in permitted_resources["corpora"]:
                    if permitted_resources["corpora"][c]["read"]:
                        result["corpora"].append(utils.normalize_corpus_id(c))
            return result

    return {}


class Auth(auth.Authorizer):
    """Authorizer class that checks if the user has access to protected corpora based on the authentication response."""

    @classmethod
    def openapi_security(
        cls,
        config: PluginConfig,  # ruff: ignore[unused-class-method-argument]
    ) -> tuple[dict[str, dict[str, str]], list[dict[str, list[str]]]]:
        """Document the HTTP Basic credentials consumed by this plugin.

        Returns:
            OpenAPI security schemes and operation requirements.
        """
        return {"basicAuth": {"type": "http", "scheme": "basic"}}, [{"basicAuth": []}]

    def cache_vary_headers(self) -> tuple[str, ...]:  # ruff: ignore[no-self-use]
        """Vary private cached responses by HTTP Basic credentials.

        Returns:
            The authorization header used by this plugin.
        """
        return ("Authorization",)

    async def _fetch_protection_info(self, corpora: list[str], auth_ctx: AuthContext) -> dict[str, auth.ProtectionInfo]:
        """Fetch per-corpus protection metadata from CWB.

        Returns:
            Protection metadata keyed by corpus.
        """
        return await protection_cwb.fetch_protection_info(self.cwb, corpora, self.cache, auth_ctx)

    async def get_protected_corpora(self, auth_ctx: AuthContext) -> list[str]:
        """Get list of protected corpora.

        Returns:
            Lowercase corpus ids marked as protected. Undefined corpora are listed as protected.
        """
        return await protection_cwb.get_protected_corpora(
            self.cwb, lambda corpora: self._get_protection_info(corpora, auth_ctx)
        )

    async def check_authorization(
        self, corpora: list[str], auth_ctx: AuthContext
    ) -> tuple[bool, list[str], str | None]:
        """Take a list of corpora, and check if the user has access to them.

        Args:
            corpora: A list of corpora to check access for.
            auth_ctx: The authentication context.

        Returns:
            A tuple containing:
                - A boolean indicating if access is granted.
                - A list of unauthorized corpora (if access is denied).
                - An optional message (not used in this implementation).
        """
        protection_info = await self._get_protection_info(corpora, auth_ctx)
        protected_requested = [corpus for corpus in corpora if protection_info[corpus].protected]
        if protected_requested:
            auth = _authenticate_from_auth_header(auth_ctx.request.headers.get("Authorization"), self.config)
            unauthorized = [corpus for corpus in protected_requested if corpus not in auth.get("corpora", [])]
            if not auth or unauthorized:
                return False, unauthorized, None
        return True, [], None


AUTHORIZER_CLASS = Auth
