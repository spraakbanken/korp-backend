"""Unit tests for parsing the KWIC rows of CQP output in `korp.api.routers.concordance`."""

from korp.api.routers.concordance import ConcordanceParameters, query_parse_lines
from korp.cqp import LEFT_DELIM, RIGHT_DELIM


class TestQueryParseLines:
    """Tests for `query_parse_lines`."""

    @staticmethod
    def test_aligned_lines_of_skipped_row() -> None:
        """Test that the aligned lines of a row that is skipped are skipped, too.

        The base rows with a structure with values but no attribute name, such as `<line 1>`, are skipped when the
        structure is requested, but the aligned corpus does not have the structure, so its lines can be parsed.
        """
        corpus = "src|tgt"
        params = ConcordanceParameters(corpora=[corpus], cqp_query=["[]"], attributes={"word", "line"})
        attrs = {"src": {"p": ["word"], "s": ["line"]}, "tgt": {"p": ["word"], "s": []}}
        lines = [
            f"1: <line 1>a1 {LEFT_DELIM} a2 {RIGHT_DELIM}</line>",
            "-->tgt: x1",
            f"5: b1 {LEFT_DELIM} b2 {RIGHT_DELIM} b3",
            "-->tgt: y1",
            f"9: <line 2>c1 {LEFT_DELIM} c2 {RIGHT_DELIM}</line>",
            "-->tgt: z1",
        ]
        kwic = query_parse_lines(params, corpus, lines, attrs)
        assert len(kwic) == 1
        assert [token["word"] for token in kwic[0]["tokens"]] == ["b1", "b2", "b3"]
        assert kwic[0]["aligned"] == {"tgt": [{"word": "y1", "attributes": {}}]}
