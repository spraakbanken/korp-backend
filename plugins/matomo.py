"""Optional Matomo request tracking.

Install the `matomo` extra and enable `plugins.matomo` in `PLUGINS`. Configure middleware options in the
`plugins.matomo` entry of `PLUGINS_CONFIG`.
"""

from asgi_matomo import MatomoMiddleware
from asgi_matomo.background import BackgroundTaskMiddleware
from fastapi import FastAPI

from korp.plugin import PluginConfig, copy_config


def setup(app: FastAPI, config: PluginConfig) -> None:
    """Register Matomo middleware with this plugin's configuration.

    Args:
        app: Application being configured.
        config: Matomo middleware options.

    Raises:
        ValueError: If a required middleware option is missing.
    """
    missing = [key for key in ("matomo_url", "idsite") if key not in config]
    if missing:
        raise ValueError(f"Missing options in PLUGINS_CONFIG[{__name__!r}]: {', '.join(missing)}")
    app.add_middleware(MatomoMiddleware, **copy_config(config))
    app.add_middleware(BackgroundTaskMiddleware)
