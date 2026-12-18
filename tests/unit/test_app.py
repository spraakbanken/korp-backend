"""Unit tests for the app factory `korp.app.create_app`."""

from collections.abc import Callable
from contextlib import AbstractContextManager

import pytest
from fastapi.testclient import TestClient

from korp.cwb import CWB


@pytest.mark.parametrize(
    ("version", "message"),
    [
        ((3, 4, 24), "is 3.4.24"),
        (None, "is an unknown version"),
    ],
)
def test_unsupported_cqp_version(
    client_factory: Callable[..., AbstractContextManager[TestClient]],
    monkeypatch: pytest.MonkeyPatch,
    version: tuple[int, ...] | None,
    message: str,
) -> None:
    """Test that the app does not start with an unsupported or unknown version of CQP."""
    monkeypatch.setattr(CWB, "get_cqp_version", lambda _self: version)

    with pytest.raises(RuntimeError, match=r"Korp requires CQP 3\.4\.25 or newer, but .* " + message), client_factory():
        pass
