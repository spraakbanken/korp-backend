"""Pytest tests for the Korp `/concordance` endpoint."""

import base64
import json
import zlib
from collections.abc import Callable
from http import HTTPStatus
from typing import Any, TypeAlias

import pytest
from fastapi.testclient import TestClient

from korp.api.routers import concordance
from korp.config import settings
from tests.testutils import validate_ndjson_contract


@pytest.fixture
def concordance_testcorpus(get_json: Callable, corpora: list[str]) -> Callable[..., dict]:  # ruff: ignore[unused-function-argument]
    """Return function returning JSON response for `/concordance` to testcorpus.

    The returned function takes as its parameters the CQP query, possible additional query parameters and Korp
    configuration parameters. It returns the JSON response for `/concordance` to corpus "testcorpus" with the given
    parameters (and cache=false).
    """

    def _concordance_testcorpus(
        cqp: str,
        params: dict | None = None,
        config: dict | None = None,
        expected_status_code: int = 200,
    ) -> dict:
        query = {
            "corpora": "testcorpus",
            "cqp": cqp,
            "cache": "false",
        }
        query.update(params or {})
        return get_json("/concordance", params=query, config=config, expected_status_code=expected_status_code)

    return _concordance_testcorpus


@pytest.fixture
def concordance_sample_testcorpus(get_json: Callable, corpora: list[str]) -> Callable[..., dict]:  # ruff: ignore[unused-function-argument]
    """Return function returning JSON response for `/concordance/sample` to testcorpus."""

    def _concordance_sample_testcorpus(cqp: str, params: dict | None = None, config: dict | None = None) -> dict:
        query = {
            "corpora": "testcorpus",
            "cqp": cqp,
            "cache": "false",
        }
        query.update(params or {})
        return get_json("/concordance/sample", params=query, config=config)

    return _concordance_sample_testcorpus


@pytest.fixture
def concordance_testcorpus7(concordance_testcorpus: Callable[..., dict]) -> Callable[..., dict]:
    """Return function returning JSON response for `/concordance` to testcorpus7.

    The returned function takes the same parameters as the one returned by `concordance_testcorpus`.
    """

    def _concordance_testcorpus7(cqp: str, params: dict | None = None, **kwargs: Any) -> dict:
        return concordance_testcorpus(cqp, {"corpora": "testcorpus7", **(params or {})}, **kwargs)

    return _concordance_testcorpus7


@pytest.fixture
def concordance_sample_testcorpus7(concordance_sample_testcorpus: Callable[..., dict]) -> Callable[..., dict]:
    """Return function returning JSON response for `/concordance/sample` to testcorpus7."""

    def _concordance_sample_testcorpus7(cqp: str, params: dict | None = None) -> dict:
        return concordance_sample_testcorpus(cqp, {"corpora": "testcorpus7", **(params or {})})

    return _concordance_sample_testcorpus7


@pytest.fixture
def concordance_testcorpus_kwic_rows(
    concordance_testcorpus: Callable[..., dict],
) -> Callable[..., dict]:
    """Return a function to test the effect of `MAX_KWIC_ROWS`.

    The returned function takes as its parameters the value for `MAX_KWIC_ROWS` and the number of rows to request. It
    returns the JSON response for `/concordance` to corpus "testcorpus" with CQP query "[]" (any word) from the
    beginning of
    the corpus (offset=0).
    """

    def _concordance_testcorpus_kwic_rows(max_rows: int, request_rows: int, expected_status_code: int = 200) -> dict:
        return concordance_testcorpus(
            "[]",
            {
                "offset": "0",
                "limit": str(request_rows),
            },
            {"MAX_KWIC_ROWS": max_rows},
            expected_status_code,
        )

    return _concordance_testcorpus_kwic_rows


class TestConcordance:
    """Tests for `/concordance`."""

    @staticmethod
    def test_concordance_single_corpus(concordance_testcorpus: Callable[..., dict]) -> None:
        """Test a simple concordance search on a single corpus."""
        data = concordance_testcorpus('[lemma="this"]', {"attributes": "lemma"})
        kwic = data["kwic"]
        assert len(kwic) == data["total_hits"]
        assert kwic
        for row in kwic:
            for token in row["tokens"]:
                assert "word" in token
                assert "lemma" in token["attributes"]
                assert "word" not in token["attributes"]

    @staticmethod
    def test_concordance_max_kwic_rows(concordance_testcorpus_kwic_rows: Callable[[int, int], dict]) -> None:
        """Test a concordance search requesting `MAX_KWIC_ROWS` results."""
        num = 1
        data = concordance_testcorpus_kwic_rows(num, num)
        assert len(data["kwic"]) == num

    @staticmethod
    def test_concordance_max_kwic_exceeded(concordance_testcorpus_kwic_rows: Callable[..., dict]) -> None:
        """Test a concordance search requesting `MAX_KWIC_ROWS` + 1 results."""
        num = 1
        data = concordance_testcorpus_kwic_rows(num, num + 1, 422)
        errmsg = f"At most {num} KWIC rows can be returned per call."
        assert data["code"] == "invalid_request"
        assert errmsg in data["detail"]

    @staticmethod
    def test_concordance_max_kwic_unlimited(concordance_testcorpus_kwic_rows: Callable[[int, int], dict]) -> None:
        """Test a concordance search with `MAX_KWIC_ROWS` = 0."""
        # testcorpus does not contain 1,000,000 tokens, so the following should return all hits. MAX_KWIC_ROWS is tested
        # before returning the data.
        data = concordance_testcorpus_kwic_rows(0, 1000000)
        assert len(data["kwic"]) == data["total_hits"]

    @staticmethod
    def test_concordance_invalid_cqp_surfaces_cqp_error(concordance_testcorpus: Callable[..., dict]) -> None:
        """Test that invalid CQP in parallel concordance search exposes the underlying CQP error."""
        data = concordance_testcorpus("unquoted", config={"MAX_KWIC_ROWS": 0}, expected_status_code=400)

        assert data["code"] == "cqp_error"
        assert "Corpus ``unquoted'' is undefined" in data["detail"]


def _kwic_hits(data: dict) -> list[tuple[str, int]]:
    """Return the corpus and the corpus position of the match of each KWIC row in `data`."""
    return [(row["corpus"], row["matches"][0]["position"]) for row in data["kwic"]]


def _decode_pagination_state(pagination_state: str) -> list[str]:
    """Return the checksum and the `corpus:hits` items of `pagination_state` as a list.

    Independent of `concordance._decode_pagination_state`, so that the tests do not rely on the code they test.
    """
    return zlib.decompress(base64.urlsafe_b64decode(pagination_state)).decode().split(";")


def _encode_pagination_state(items: list[str]) -> str:
    """Return `pagination_state` encoded from the checksum and the `corpus:hits` items in `items`."""
    return base64.urlsafe_b64encode(zlib.compress(";".join(items).encode())).decode()


# The corpora of the requests in an order other than the sorted one, and the same corpora sorted
_REQUEST_CORPORA = ("testcorpus5", "testcorpus")
_SORTED_CORPORA = tuple(sorted(_REQUEST_CORPORA))

# Query parameters, Korp configuration and the expected order of the corpora
CorpusOrderCase: TypeAlias = tuple[dict, dict, list[str]]


@pytest.fixture(
    params=[
        pytest.param(({}, {}, _SORTED_CORPORA), id="default"),
        pytest.param(({"sort_corpora": "false"}, {}, _REQUEST_CORPORA), id="sort_corpora=false"),
        pytest.param(
            ({}, {"CONCORDANCE_SORT_CORPORA_DEFAULT": False}, _REQUEST_CORPORA),
            id="CONCORDANCE_SORT_CORPORA_DEFAULT=False",
        ),
    ]
)
def corpus_order_case(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> CorpusOrderCase:
    """Return query parameters and Korp configuration for sorting corpora, and the expected order of the corpora.

    The query parameters include `corpora` with the corpora in `_REQUEST_CORPORA`.
    """
    # `create_app` changes the global settings, so restore `CONCORDANCE_SORT_CORPORA_DEFAULT` after the test
    monkeypatch.setattr(settings, "CONCORDANCE_SORT_CORPORA_DEFAULT", settings.CONCORDANCE_SORT_CORPORA_DEFAULT)
    params, config, expected_corpora = request.param
    return {"corpora": ",".join(_REQUEST_CORPORA), **params}, config, list(expected_corpora)


class TestConcordanceCorpusOrder:
    """Tests for the order of corpora in `/concordance` results.

    The corpora testcorpus and testcorpus5 have 7 tokens each, so the CQP query `[]` (any token) has a hit at each
    corpus position 0-6 in both.
    """

    # The number of tokens in each corpus
    corpus_size = 7

    def test_corpus_order(
        self, concordance_testcorpus: Callable[..., dict], corpus_order_case: CorpusOrderCase
    ) -> None:
        """Test that the corpora in the results are in the expected order."""
        params, config, expected_corpora = corpus_order_case
        data = concordance_testcorpus("[]", {**params, "limit": "14"}, config)

        assert data["corpus_order"] == expected_corpora
        assert list(data["hits_by_corpus"]) == expected_corpora
        assert _kwic_hits(data) == [(corpus, pos) for corpus in expected_corpora for pos in range(self.corpus_size)]

    @staticmethod
    def test_corpus_order_page(concordance_testcorpus: Callable[..., dict], corpus_order_case: CorpusOrderCase) -> None:
        """Test that a page of results crossing the boundary of two corpora follows the expected corpus order."""
        params, config, (first, second) = corpus_order_case
        data = concordance_testcorpus("[]", {**params, "limit": "4", "offset": "5"}, config)

        assert data["corpus_order"] == [first, second]
        assert _kwic_hits(data) == [(first, 5), (first, 6), (second, 0), (second, 1)]

    @staticmethod
    def test_corpus_order_page_from_pagination_state(
        concordance_testcorpus: Callable[..., dict], corpus_order_case: CorpusOrderCase
    ) -> None:
        """Test that the results follow the expected corpus order even if `pagination_state` has the corpora reversed.

        Request a page of results crossing the boundary of two corpora with the reversed `pagination_state` of the
        first page. Test the KWIC rows, `hits_by_corpus` and the corpora in the returned `pagination_state`. The
        checksum in `pagination_state` does not depend on the order of the corpora.
        """
        params, config, expected_corpora = corpus_order_case
        first, second = expected_corpora
        params = {**params, "limit": "4"}
        pagination_state = concordance_testcorpus("[]", params, config)["pagination_state"]
        checksum, *hits = _decode_pagination_state(pagination_state)
        params["pagination_state"] = _encode_pagination_state([checksum, *reversed(hits)])
        data = concordance_testcorpus("[]", {**params, "offset": "5", "debug": "true"}, config)

        assert data["debug"].get("pagination_state_read")
        assert "pagination_state_checksum_mismatch" not in data["debug"]
        assert _kwic_hits(data) == [(first, 5), (first, 6), (second, 0), (second, 1)]
        assert list(data["hits_by_corpus"]) == expected_corpora
        _, *hits = _decode_pagination_state(data["pagination_state"])
        assert [corpus_hits.partition(":")[0] for corpus_hits in hits] == expected_corpora

    def test_corpus_order_duplicates_removed(self, concordance_testcorpus: Callable[..., dict]) -> None:
        """Test that duplicate corpora are removed also when the corpora are not sorted."""
        data = concordance_testcorpus("[]", {"corpora": "testcorpus,TESTCORPUS", "sort_corpora": "false"})

        assert data["corpus_order"] == ["testcorpus"]
        assert data["total_hits"] == self.corpus_size

    @staticmethod
    @pytest.mark.usefixtures("corpora")
    def test_corpus_order_stream(client: TestClient) -> None:
        """Test that the progress events of a streamed response follow the order of the corpora in the request.

        The first progress event lists the corpora, and each following one reports the corpus whose processing just
        finished. The per-corpus events follow the order of the corpora only from the serial query loop; here it
        covers both corpora, as nothing is cached and the 7 hits of the first corpus do not fill the default `limit`
        of 10.
        """
        params = {
            "corpora": ",".join(_REQUEST_CORPORA),
            "cqp": "[]",
            "sort_corpora": "false",
            "stream": "true",
            "cache": "false",
        }
        response = client.get("/concordance", params=params)
        assert response.status_code == HTTPStatus.OK, response.text
        validate_ndjson_contract(response.text, concordance.ConcordanceResponse)
        events = [json.loads(line) for line in response.text.splitlines() if line.strip()]
        progress_events = [event for event in events if event["event"] == "progress"]

        assert progress_events[0]["corpora"] == list(_REQUEST_CORPORA)
        assert [event["corpus"] for event in progress_events[1:]] == list(_REQUEST_CORPORA)

    @staticmethod
    def test_sort_corpora_invalid(concordance_testcorpus: Callable[..., dict]) -> None:
        """Test that a non-boolean value of `sort_corpora` is rejected instead of being treated as omitted."""
        data = concordance_testcorpus("[]", {"sort_corpora": "maybe"}, expected_status_code=422)

        assert data["code"] == "invalid_request"
        assert data["errors"]
        assert all(error["loc"][:2] == ["query", "sort_corpora"] for error in data["errors"])


class TestConcordanceSample:
    """Tests for `/concordance/sample`."""

    @staticmethod
    def test_concordance_sample_no_hit_returns_empty_kwic(concordance_sample_testcorpus: Callable[..., dict]) -> None:
        """Test that a sample concordance search with no matches returns an empty KWIC list."""
        data = concordance_sample_testcorpus('[word="__definitely_not_in_testcorpus__"]')

        assert data["kwic"] == []
        assert "total_hits" not in data
        assert "hits_by_corpus" not in data
        assert "pagination_state" not in data

    @staticmethod
    def test_concordance_sample_hit_omits_hit_counts(concordance_sample_testcorpus: Callable[..., dict]) -> None:
        """Test that a sample hit does not expose capped per-corpus hit counts."""
        data = concordance_sample_testcorpus("[]")

        assert len(data["kwic"]) == 1
        assert data["corpus_order"] == ["testcorpus"]
        assert "total_hits" not in data
        assert "hits_by_corpus" not in data
        assert "pagination_state" not in data


def _row_words(row: dict) -> list[str]:
    """Return the words of the tokens in KWIC row `row`."""
    return [token["word"] for token in row["tokens"]]


def _row_match(row: dict) -> tuple[int, int]:
    """Return the start and end of the (single) match in KWIC row `row`."""
    match = row["matches"][0]
    return match["start"], match["end"]


class TestConcordanceContext:
    """Tests for the context parameters of `/concordance` and `/concordance/sample`.

    testcorpus7 has two paragraphs with five sentences. Each word is "pXsYwZ" for word Z in sentence Y in paragraph X.
    Its `line` structures cross sentence boundaries but not paragraph boundaries.
    """

    @staticmethod
    @pytest.mark.parametrize(
        ("cqp", "default_context", "expected_words", "expected_match"),
        [
            ('[word="p1s3w1"]', "2 words", ["p1s2w2", "p1s2w3", "p1s3w1", "p1s3w2", "p1s3w3"], (2, 3)),
            ('[word="p1s3w1"]', "1 word", ["p1s2w3", "p1s3w1", "p1s3w2"], (1, 2)),
            ('[word="p1s1w1"]', "2 words", ["p1s1w1", "p1s1w2", "p1s1w3"], (0, 1)),
            ('[word="p1s3w2"]', "1 sentence", ["p1s3w1", "p1s3w2", "p1s3w3", "p1s3w4"], (1, 2)),
            (
                '[word="p1s3w2"]',
                "2 sentence",
                ["p1s2w1", "p1s2w2", "p1s2w3", "p1s3w1", "p1s3w2", "p1s3w3", "p1s3w4", "p2s4w1", "p2s4w2", "p2s4w3"],
                (4, 5),
            ),
            ('[word="p1s3w1"] [word="p1s3w2"]', "1 sentence", ["p1s3w1", "p1s3w2", "p1s3w3", "p1s3w4"], (0, 2)),
            ('[word="p1s2w2"]', "1 line", ["p1s1w4", "p1s2w1", "p1s2w2"], (2, 3)),
            (
                '[word="p2s4w3"]',
                "1 paragraph",
                ["p2s4w1", "p2s4w2", "p2s4w3", "p2s5w1", "p2s5w2", "p2s5w3", "p2s5w4"],
                (2, 3),
            ),
        ],
    )
    def test_default_context(
        concordance_testcorpus7: Callable[..., dict],
        cqp: str,
        default_context: str,
        expected_words: list[str],
        expected_match: tuple[int, int],
    ) -> None:
        """Test `default_context` in words and in structures."""
        data = concordance_testcorpus7(cqp, {"default_context": default_context})
        assert len(data["kwic"]) == 1
        row = data["kwic"][0]
        assert _row_words(row) == expected_words
        assert _row_match(row) == expected_match

    @staticmethod
    def test_corpus_context(concordance_testcorpus7: Callable[..., dict]) -> None:
        """Test that `context` overrides `default_context` for the corpus."""
        data = concordance_testcorpus7(
            '[word="p1s2w1"]', {"default_context": "1 paragraph", "context": "testcorpus7:1 sentence"}
        )
        row = data["kwic"][0]
        assert _row_words(row) == ["p1s2w1", "p1s2w2", "p1s2w3"]
        assert _row_match(row) == (0, 1)

    @staticmethod
    def test_corpus_context_other_corpus(concordance_testcorpus7: Callable[..., dict]) -> None:
        """Test that `context` for another corpus leaves `default_context` in effect."""
        data = concordance_testcorpus7(
            '[word="p1s2w1"]', {"default_context": "1 word", "context": "testcorpus:1 sentence"}
        )
        row = data["kwic"][0]
        assert _row_words(row) == ["p1s1w4", "p1s2w1", "p1s2w2"]
        assert _row_match(row) == (1, 2)

    @staticmethod
    @pytest.mark.parametrize(
        ("params", "expected_words", "expected_match"),
        [
            (
                {"left_context": "testcorpus7:1 word", "right_context": "testcorpus7:1 sentence"},
                ["p1s2w3", "p1s3w1", "p1s3w2", "p1s3w3", "p1s3w4"],
                (1, 2),
            ),
            (
                {"left_context": "testcorpus7:1 sentence", "right_context": "testcorpus7:4 words"},
                ["p1s3w1", "p1s3w2", "p1s3w3", "p1s3w4", "p2s4w1"],
                (0, 1),
            ),
            # The side without a corpus-specific value uses `default_context`
            (
                {"left_context": "testcorpus7:0 words", "default_context": "1 line"},
                ["p1s3w1", "p1s3w2"],
                (0, 1),
            ),
        ],
    )
    def test_asymmetric_context(
        concordance_testcorpus7: Callable[..., dict],
        params: dict,
        expected_words: list[str],
        expected_match: tuple[int, int],
    ) -> None:
        """Test asymmetric `left_context` and `right_context`."""
        data = concordance_testcorpus7('[word="p1s3w1"]', params)
        row = data["kwic"][0]
        assert _row_words(row) == expected_words
        assert _row_match(row) == expected_match

    @staticmethod
    def test_sample_default_context(concordance_sample_testcorpus7: Callable[..., dict]) -> None:
        """Test `default_context` in `/concordance/sample`."""
        data = concordance_sample_testcorpus7('[word="p2s4w2"]', {"default_context": "1 sentence"})
        row = data["kwic"][0]
        assert _row_words(row) == ["p2s4w1", "p2s4w2", "p2s4w3"]
        assert _row_match(row) == (1, 2)

    @staticmethod
    @pytest.mark.parametrize(
        ("cqp", "default_context", "expected_words", "expected_match"),
        [
            # Lines cross sentence boundaries
            ('[word="p1s2w2"]', "1 line/1 sentence", ["p1s2w1", "p1s2w2"], (1, 2)),
            ('[word="p1s2w2"]', "1 sentence/1 line", ["p1s2w1", "p1s2w2"], (1, 2)),
            ('[word="p1s2w2"]', "3 line/1 sentence", ["p1s2w1", "p1s2w2", "p1s2w3"], (1, 2)),
            ('[word="p1s2w2"]', "1 line/2 sentence", ["p1s1w4", "p1s2w1", "p1s2w2"], (2, 3)),
            # An attribute of a structure limits as the structure
            ('[word="p1s2w2"]', "3 line/1 sentence_id", ["p1s2w1", "p1s2w2", "p1s2w3"], (1, 2)),
            # A structure limits a context in words
            ('[word="p2s4w1"]', "1 paragraph/2 words", ["p2s4w1", "p2s4w2", "p2s4w3"], (0, 1)),
            # A count of 0 leaves no context
            ('[word="p1s2w2"]', "0 words/1 sentence", ["p1s2w2"], (0, 1)),
            ('[word="p1s2w2"]', "1 sentence/0 line", ["p1s2w2"], (0, 1)),
            # Also in the last sentence, where CQP would give 20 words for `0 sentence`
            ('[word="p2s5w2"]', "0 sentence/1 paragraph", ["p2s5w2"], (0, 1)),
            # The match crosses a sentence boundary
            ('[word="p1s2w3"] [word="p1s3w1"]', "1 sentence/1 line", ["p1s2w3", "p1s3w1", "p1s3w2"], (0, 2)),
        ],
    )
    def test_combined_default_context(
        concordance_testcorpus7: Callable[..., dict],
        cqp: str,
        default_context: str,
        expected_words: list[str],
        expected_match: tuple[int, int],
    ) -> None:
        """Test combined `default_context` values."""
        data = concordance_testcorpus7(cqp, {"default_context": default_context})
        assert len(data["kwic"]) == 1
        row = data["kwic"][0]
        assert _row_words(row) == expected_words
        assert _row_match(row) == expected_match
        assert all("structs" not in token for token in row["tokens"])

    @staticmethod
    @pytest.mark.parametrize(
        "default_context",
        [
            "30 words/2 sentence/1 paragraph",
            "1 paragraph/2 sentence/30 words",
            "2 sentence / 1 paragraph / 30 words",
            "2 sentence/1 paragraph",
        ],
    )
    def test_combined_context_order(concordance_testcorpus7: Callable[..., dict], default_context: str) -> None:
        """Test that combined context parts give two sentences, but not beyond the paragraph, in any order."""
        data = concordance_testcorpus7('[word="p1s3w2"]', {"default_context": default_context})
        assert len(data["kwic"]) == 1
        row = data["kwic"][0]
        assert _row_words(row) == ["p1s2w1", "p1s2w2", "p1s2w3", "p1s3w1", "p1s3w2", "p1s3w3", "p1s3w4"]
        assert _row_match(row) == (4, 5)
        assert all("structs" not in token for token in row["tokens"])

    @staticmethod
    @pytest.mark.parametrize("default_context", ["1 sentence/1 nosuchstruct", "1 sentence/1 lemma"])
    def test_combined_context_missing_structure(
        concordance_testcorpus7: Callable[..., dict], default_context: str
    ) -> None:
        """Test that a missing structure or a positional attribute has no effect as a limit and is not shown."""
        data = concordance_testcorpus7('[word="p1s2w2"]', {"default_context": default_context})
        row = data["kwic"][0]
        assert _row_words(row) == ["p1s2w1", "p1s2w2", "p1s2w3"]
        assert all(token["attributes"] == {} for token in row["tokens"])

    @staticmethod
    def test_combined_corpus_context(concordance_testcorpus7: Callable[..., dict]) -> None:
        """Test a combined `context` value for the corpus."""
        data = concordance_testcorpus7(
            '[word="p1s2w2"]', {"default_context": "1 paragraph", "context": "testcorpus7:1 line/1 sentence"}
        )
        row = data["kwic"][0]
        assert _row_words(row) == ["p1s2w1", "p1s2w2"]
        assert _row_match(row) == (1, 2)

    @staticmethod
    @pytest.mark.parametrize(
        ("cqp", "params", "expected_words", "expected_match"),
        [
            (
                '[word="p1s3w2"]',
                {"left_context": "testcorpus7:1 line/1 sentence", "right_context": "testcorpus7:3 words/1 paragraph"},
                ["p1s3w1", "p1s3w2", "p1s3w3", "p1s3w4"],
                (1, 2),
            ),
            (
                '[word="p1s2w2"]',
                {"left_context": "testcorpus7:2 words", "right_context": "testcorpus7:1 line/1 sentence"},
                ["p1s1w4", "p1s2w1", "p1s2w2"],
                (2, 3),
            ),
            # The right side uses `default_context`
            (
                '[word="p1s2w2"]',
                {"left_context": "testcorpus7:1 sentence/1 line", "default_context": "1 word"},
                ["p1s2w1", "p1s2w2", "p1s2w3"],
                (1, 2),
            ),
            # The left side uses a combined `default_context`
            (
                '[word="p1s2w2"]',
                {"right_context": "testcorpus7:1 word", "default_context": "1 line/1 sentence"},
                ["p1s2w1", "p1s2w2", "p1s2w3"],
                (1, 2),
            ),
        ],
    )
    def test_combined_asymmetric_context(
        concordance_testcorpus7: Callable[..., dict],
        cqp: str,
        params: dict,
        expected_words: list[str],
        expected_match: tuple[int, int],
    ) -> None:
        """Test asymmetric `left_context` and `right_context` with combined values."""
        data = concordance_testcorpus7(cqp, params)
        row = data["kwic"][0]
        assert _row_words(row) == expected_words
        assert _row_match(row) == expected_match

    @staticmethod
    @pytest.mark.parametrize("attributes", ["sentence", "sentence_id", "sentence,line", "line_n"])
    def test_combined_context_structure_markers(concordance_testcorpus7: Callable[..., dict], attributes: str) -> None:
        """Test that only the requested structures of the limits are marked in the tokens.

        The markers are the same as with the corresponding single context value.
        """
        combined = concordance_testcorpus7(
            '[word="p1s2w2"]', {"default_context": "3 line/1 sentence", "attributes": attributes}
        )
        single = concordance_testcorpus7('[word="p1s2w2"]', {"default_context": "1 sentence", "attributes": attributes})
        assert combined["kwic"] == single["kwic"]
        structs = [token.get("structs", {}) for token in combined["kwic"][0]["tokens"]]
        # Sentence markers only with sentence attributes requested, line markers only with line attributes
        has_sentence = "sentence" in attributes
        assert any("sentence" in struct.get("close", []) for struct in structs) == has_sentence
        assert any("line" in struct.get("close", []) for struct in structs) == ("line" in attributes)

    @staticmethod
    def test_combined_context_free_order(concordance_testcorpus7: Callable[..., dict]) -> None:
        """Test that a free-order search merges the rows that have the same context after limiting it."""
        params = {"free_order": "true", "default_within": "sentence"}
        cqp = '[word="p1s2w1"] [word="p1s2w3"]'
        data = concordance_testcorpus7(cqp, {**params, "default_context": "2 words"})
        assert [_row_words(row) for row in data["kwic"]] == [
            ["p1s1w3", "p1s1w4", "p1s2w1", "p1s2w2", "p1s2w3"],
            ["p1s2w1", "p1s2w2", "p1s2w3", "p1s3w1", "p1s3w2"],
        ]
        data = concordance_testcorpus7(cqp, {**params, "default_context": "2 words/1 sentence"})
        assert len(data["kwic"]) == 1
        row = data["kwic"][0]
        assert _row_words(row) == ["p1s2w1", "p1s2w2", "p1s2w3"]
        assert [(match["start"], match["end"]) for match in row["matches"]] == [(0, 1), (2, 3)]

    @staticmethod
    @pytest.mark.parametrize(
        "params",
        [
            {"default_context": "20 chars"},
            {"context": "testcorpus7:10 characters"},
            {"left_context": "testcorpus7:1 char"},
            {"default_context": "10 chars/1 sentence"},
            {"context": "testcorpus7:1 sentence/10 characters"},
            {"right_context": "testcorpus7:5 words/10 char"},
        ],
    )
    def test_character_context_rejected(concordance_testcorpus7: Callable[..., dict], params: dict) -> None:
        """Test that contexts in characters are rejected, also in combined values."""
        data = concordance_testcorpus7('[word="p1s2w2"]', params, expected_status_code=422)
        assert data["code"] == "invalid_request"
        assert "Character-based contexts are not supported" in data["detail"]

    @staticmethod
    def test_sample_combined_context(concordance_sample_testcorpus7: Callable[..., dict]) -> None:
        """Test a combined `default_context` in `/concordance/sample`."""
        data = concordance_sample_testcorpus7('[word="p1s2w2"]', {"default_context": "1 line/1 sentence"})
        row = data["kwic"][0]
        assert _row_words(row) == ["p1s2w1", "p1s2w2"]
        assert _row_match(row) == (1, 2)
