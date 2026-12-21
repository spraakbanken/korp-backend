"""Regression tests for early and undated periods in Korp's time statistics."""

from types import SimpleNamespace
from typing import Any, cast

import anyio
import pytest

from korp.api.params import Granularity, TimeStrategy
from korp.api.routers import frequencies, token_distribution


@pytest.mark.parametrize(
    ("granularity", "date_from", "date_to", "start", "end"),
    [
        (Granularity.year, "0001-01-01", "0001-12-31", "0001-01-01", "0001-12-31"),
        (Granularity.month, "0050-03-01", "0050-03-31", "0050-03-01", "0050-03-31"),
        (Granularity.month, "0001-01-01", "0001-12-31", "0001-01-01", "0001-12-31"),
        (Granularity.day, "0050-03-15", "0050-03-15", "0050-03-15", "0050-03-15"),
        (Granularity.day, "0999-03-15", "0999-03-15", "0999-03-15", "0999-03-15"),
        (
            Granularity.hour,
            "0001-01-01 01:00:00",
            "0001-01-01 01:59:59",
            "0001-01-01T01:00:00",
            "0001-01-01T01:59:59",
        ),
        (
            Granularity.minute,
            "0001-01-01 01:02:00",
            "0001-01-01 01:02:59",
            "0001-01-01T01:02:00",
            "0001-01-01T01:02:59",
        ),
        (
            Granularity.second,
            "0001-01-01 01:02:03",
            "0001-01-01 01:02:03",
            "0001-01-01T01:02:03",
            "0001-01-01T01:02:03",
        ),
    ],
)
def test_early_token_period_with_undated_tokens(
    granularity: Granularity, date_from: str, date_to: str, start: str, end: str
) -> None:
    """Keep early periods and undated tokens in their own buckets."""
    data = token_distribution.build_token_distribution(
        [
            {"corpus": "sample", "df": date_from, "dt": date_to, "sum": 10},
            {"corpus": "sample", "df": "0000-00-00", "dt": "0000-00-00", "sum": 5},
        ],
        granularity=granularity,
    )
    periods = [{"start": start, "end": end, "tokens": 10}, {"dated": False, "tokens": 5}]

    assert token_distribution.serialize_token_distribution(data) == {
        "combined": periods,
        "corpora": {"sample": periods},
    }


@pytest.mark.parametrize("strategy", list(TimeStrategy))
def test_unknown_year_and_half_dated_rows(strategy: TimeStrategy) -> None:
    """Keep token counts when either date is missing or has an unknown year."""
    data = token_distribution.build_token_distribution(
        [
            {"corpus": "unknown_year", "df": "0000-01-01", "dt": "0000-12-31", "sum": 2},
            {"corpus": "no_start", "df": "0000-00-00", "dt": "0050-03-31", "sum": 3},
            {"corpus": "no_end", "df": "0050-03-01", "dt": None, "sum": 5},
        ],
        granularity=Granularity.month,
        strategy=strategy,
    )

    assert token_distribution.serialize_token_distribution(data) == {
        "combined": [{"dated": False, "tokens": 10}],
        "corpora": {
            "unknown_year": [{"dated": False, "tokens": 2}],
            "no_start": [{"dated": False, "tokens": 3}],
            "no_end": [{"dated": False, "tokens": 5}],
        },
    }


def test_frequency_time_early_periods(monkeypatch: pytest.MonkeyPatch) -> None:
    """Align hits from padded CQP dates with corpus token counts in year 1."""
    monkeypatch.setattr(
        frequencies,
        "frequency_query_worker",
        lambda **_: (["  2 00011201\t00011231", "  1 00000000\t00011231"], 3, 300),
    )

    async def distribution(**_kwargs: Any) -> token_distribution.TokenDistributionData:  # ruff: ignore[unused-async]
        return token_distribution.build_token_distribution(
            [
                {"corpus": "A", "df": "0001-11-01", "dt": "0002-01-31", "sum": 100},
                {"corpus": "A", "df": "0000-00-00", "dt": "0001-12-31", "sum": 5},
            ],
            granularity=Granularity.month,
        )

    monkeypatch.setattr(token_distribution, "get_token_distribution", distribution)

    async def run() -> dict[str, Any]:
        ctx = cast(Any, SimpleNamespace(common=SimpleNamespace(cache=False, debug=False, stream=False)))
        state = frequencies._FrequencyTimeRequestState(
            frequency_params=frequencies.FrequencyParameters(corpora=["A"], cqp_query=["[]"], subcqp=[]),
            corpus_data={"corpora": {}},
            date_range=token_distribution.validate_date_range(None, None),
            effective_date_from=None,
            effective_date_to=None,
        )
        (result,) = [
            item async for item in frequencies._frequencies_time_stream(ctx, state, granularity=Granularity.month)
        ]
        assert isinstance(result, dict)
        return result

    result = anyio.run(run)
    periods = [
        {"start": "0001-11-01", "end": "0001-11-30", "absolute": 0, "relative": 0.0},
        {"start": "0001-12-01", "end": "0001-12-31", "absolute": 2, "relative": 20_000.0},
        {"start": "0002-01-01", "end": "0002-01-31", "absolute": 0, "relative": 0.0},
        {"dated": False, "absolute": 1, "relative": 200_000.0},
    ]
    assert result["corpora"]["A"][0]["periods"] == periods
    assert result["combined"][0]["periods"] == periods
