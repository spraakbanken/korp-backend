"""Pytest tests for the Korp `/concordance` endpoint."""

import base64
import zlib
from collections.abc import Callable

import pytest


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


class TestConcordanceCorpusOrder:
    """Tests for the order of corpora in `/concordance` results.

    The corpora testcorpus and testcorpus5 have 7 tokens each, so the CQP query `[]` (any token) has a hit at each
    corpus position 0-6 in both.
    """

    # The number of tokens in each corpus
    corpus_size = 7

    def test_corpus_order(self, concordance_testcorpus: Callable[..., dict]) -> None:
        """Test that the corpora in the results are in sorted order."""
        data = concordance_testcorpus("[]", {"corpora": ",".join(_REQUEST_CORPORA), "limit": "14"})

        assert data["corpus_order"] == list(_SORTED_CORPORA)
        assert list(data["hits_by_corpus"]) == list(_SORTED_CORPORA)
        assert _kwic_hits(data) == [(corpus, pos) for corpus in _SORTED_CORPORA for pos in range(self.corpus_size)]

    @staticmethod
    def test_corpus_order_page(concordance_testcorpus: Callable[..., dict]) -> None:
        """Test that a page of results crossing the boundary of two corpora follows the sorted corpus order."""
        first, second = _SORTED_CORPORA
        data = concordance_testcorpus("[]", {"corpora": ",".join(_REQUEST_CORPORA), "limit": "4", "offset": "5"})

        assert data["corpus_order"] == [first, second]
        assert _kwic_hits(data) == [(first, 5), (first, 6), (second, 0), (second, 1)]

    @staticmethod
    def test_corpus_order_page_from_pagination_state(concordance_testcorpus: Callable[..., dict]) -> None:
        """Test that the results follow the sorted corpus order even if `pagination_state` has the corpora reversed.

        Request a page of results crossing the boundary of two corpora with the reversed `pagination_state` of the
        first page. Test the KWIC rows, `hits_by_corpus` and the corpora in the returned `pagination_state`. The
        checksum in `pagination_state` does not depend on the order of the corpora.
        """
        first, second = _SORTED_CORPORA
        params = {"corpora": ",".join(_REQUEST_CORPORA), "limit": "4"}
        pagination_state = concordance_testcorpus("[]", params)["pagination_state"]
        checksum, *hits = _decode_pagination_state(pagination_state)
        params["pagination_state"] = _encode_pagination_state([checksum, *reversed(hits)])
        data = concordance_testcorpus("[]", {**params, "offset": "5", "debug": "true"})

        assert data["debug"].get("pagination_state_read")
        assert "pagination_state_checksum_mismatch" not in data["debug"]
        assert _kwic_hits(data) == [(first, 5), (first, 6), (second, 0), (second, 1)]
        assert list(data["hits_by_corpus"]) == list(_SORTED_CORPORA)
        _, *hits = _decode_pagination_state(data["pagination_state"])
        assert [corpus_hits.partition(":")[0] for corpus_hits in hits] == list(_SORTED_CORPORA)

    def test_corpus_order_duplicates_removed(self, concordance_testcorpus: Callable[..., dict]) -> None:
        """Test that duplicate corpora are removed."""
        data = concordance_testcorpus("[]", {"corpora": "testcorpus,TESTCORPUS"})

        assert data["corpus_order"] == ["testcorpus"]
        assert data["total_hits"] == self.corpus_size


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
