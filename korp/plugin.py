"""Plugin base class for the Korp API."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from fastapi import APIRouter

if TYPE_CHECKING:
    from korp.dependencies import Ctx

PluginConfig = Mapping[str, Any]
EMPTY_CONFIG: PluginConfig = MappingProxyType({})


def _freeze_config_value(value: Any) -> Any:
    """Detach a value from the plugin settings.

    Returns:
        The immutable representation of the value.

    Raises:
        TypeError: If the value has no supported JSON representation.
    """
    if isinstance(value, Mapping):
        return freeze_config(value)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_config_value(item) for item in value)
    if value is None or type(value) in {str, bool, int, float}:
        return value
    raise TypeError(f"Plugin configuration values must be JSON values (got {type(value).__name__})")


def freeze_config(config: PluginConfig) -> PluginConfig:
    """Snapshot a plugin's JSON settings.

    Returns:
        A read-only mapping with nested mappings frozen and arrays converted to tuples.

    Raises:
        TypeError: If the config contains a non-string key or unsupported value.
    """
    if not all(type(key) is str for key in config):
        raise TypeError("Plugin configuration keys must be strings")
    return MappingProxyType({key: _freeze_config_value(value) for key, value in config.items()})


def _copy_config_value(value: Any) -> Any:
    """Copy a config value.

    Returns:
        The value with any nested containers converted to ordinary dicts and lists.
    """
    if isinstance(value, Mapping):
        return copy_config(value)
    if isinstance(value, (tuple, list)):
        return [_copy_config_value(item) for item in value]
    return value


def copy_config(config: PluginConfig) -> dict[str, Any]:
    """Copy config for consumers that need mutable settings.

    Returns:
        A dictionary with nested mappings converted to dicts and arrays converted to lists.
    """
    return {key: _copy_config_value(value) for key, value in config.items()}


class Plugin(APIRouter):
    """Simple plugin class compatible with FastAPI's router API."""

    def __init__(self, name: str, import_name: str, **kwargs: Any) -> None:
        """Initialize plugin.

        Args:
            name: Plugin name.
            import_name: Plugin import name.
            **kwargs: Additional keyword arguments for APIRouter.
        """
        super().__init__(**kwargs)
        self.name = name
        self.import_name = import_name

    def config(self, ctx: Ctx) -> PluginConfig:
        """Get this plugin's read-only configuration for the current app.

        Args:
            ctx: Context of the request handled by the plugin.

        Returns:
            The configuration mapping, or an empty mapping if none was provided.
        """
        configs: Mapping[str, PluginConfig] = ctx.request.app.state.plugin_configs
        return configs.get(self.import_name, EMPTY_CONFIG)
