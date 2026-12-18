"""Unit tests for parsing the KWIC rows of CQP output in `korp.api.routers.concordance`.

In the output of CQP, the values of the positional attributes of a token are separated by `ATTRIBUTE_SEPARATOR`
(abbreviated `AS` here), the tokens by `TOKEN_SEPARATOR` (`TS`), and the structure tags in the tokens are enclosed in
`STRUCTURE_DELIMITER` (`SD`). The match is delimited by `LEFT_DELIM` (`LD`) and `RIGHT_DELIM` (`RD`), each of them a
token of its own.
"""

import logging

import pytest

from korp.api.routers.concordance import (
    ConcordanceParameters,
    _parse_line_structs,  # ruff: ignore[import-private-name]
    _parse_tokens,  # ruff: ignore[import-private-name]
    _split_line,  # ruff: ignore[import-private-name]
    _split_word,  # ruff: ignore[import-private-name]
    query_parse_lines,
)
from korp.cqp import ATTRIBUTE_SEPARATOR, LEFT_DELIM, RIGHT_DELIM, STRUCTURE_DELIMITER, TOKEN_SEPARATOR

AS = ATTRIBUTE_SEPARATOR
TS = TOKEN_SEPARATOR
SD = STRUCTURE_DELIMITER
LD = LEFT_DELIM
RD = RIGHT_DELIM


class TestSplitLine:
    """Tests for `_split_line`, which gets a line without its header (`<cpos>: `)."""

    @staticmethod
    @pytest.mark.parametrize(
        ("line", "expected"),
        [
            # The words of the left context follow a token separator, also without a PrintStructures prefix
            (TS.join(["", "a", LD, "b", RD, "c"]), ("", ["a", "b", "c"], {"start": 1, "end": 2})),
            (
                TS.join(["<text_id t1>: ", "a", LD, "b", RD, "c"]),
                ("<text_id t1>: ", ["a", "b", "c"], {"start": 1, "end": 2}),
            ),
            # No left context
            (TS.join(["", LD, "b", RD, "c"]), ("", ["b", "c"], {"start": 0, "end": 1})),
            (TS.join(["<text_id t1>: ", LD, "b", RD, "c"]), ("<text_id t1>: ", ["b", "c"], {"start": 0, "end": 1})),
            # No right context
            (TS.join(["", "a", LD, "b", RD]), ("", ["a", "b"], {"start": 1, "end": 2})),
            # A match of several tokens
            (TS.join(["", "a", LD, "b1", "b2", RD, "c"]), ("", ["a", "b1", "b2", "c"], {"start": 1, "end": 3})),
            # Empty words, `: ` and the old match delimiters as words
            (
                TS.join(["<x a: >: ", "", ": ", LD, "", RD, "---:::"]),
                ("<x a: >: ", ["", ": ", "", "---:::"], {"start": 2, "end": 3}),
            ),
        ],
    )
    def test_split_line(line: str, expected: tuple) -> None:
        """Test splitting a line into the PrintStructures prefix and the words, and finding the match."""
        assert _split_line(line) == expected

    @staticmethod
    @pytest.mark.parametrize("line", [TS.join(["", "a", "b", RD]), TS.join(["", LD, "a", "b"]), "a b c"])
    def test_no_match_delimiters(line: str) -> None:
        """Test that a line without both match delimiters raises `ValueError`."""
        with pytest.raises(ValueError, match="No match delimiters"):
            _split_line(line)


class TestParseLineStructs:
    """Tests for `_parse_line_structs`."""

    @staticmethod
    @pytest.mark.parametrize(
        ("prefix", "struct_attrs", "expected"),
        [
            ("", ["text_id"], {}),
            ("<text_id t1>: ", ["text_id"], {"text_id": "t1"}),
            # Attributes that are not printed, and an attribute without a value
            ("<b_x 2><d_x>: ", ["a_x", "b_x", "c_x", "d_x"], {"b_x": "2", "d_x": None}),
            # Values with spaces, `<`, `>` and `: `
            ("<a_x 1 2><b_x <3>: >: ", ["a_x", "b_x"], {"a_x": "1 2", "b_x": "<3>: "}),
            ("<a_x 1>:  ><b_x >< 2>: ", ["a_x", "b_x"], {"a_x": "1>:  ", "b_x": ">< 2"}),
            # `><` followed by the name of an earlier attribute or of one not in struct_attrs
            ("<a_x 1><a_x 2><b_x 3><a_x 4><c 5>: ", ["a_x", "b_x"], {"a_x": "1><a_x 2", "b_x": "3><a_x 4><c 5"}),
            # An empty value
            ("<a_x ><b_x>: ", ["a_x", "b_x"], {"a_x": "", "b_x": None}),
        ],
    )
    def test_parse_line_structs(prefix: str, struct_attrs: list[str], expected: dict) -> None:
        """Test parsing the values of PrintStructures."""
        assert _parse_line_structs(prefix, struct_attrs) == expected

    @staticmethod
    def test_value_with_tag_of_later_attribute() -> None:
        """Test that a value containing `><` followed by the name of a later attribute and a space is cut there.

        The prefix is ambiguous: CQP would print the same prefix for the values `a_x` = `1` and `b_x` = `2><b_x 3`.
        """
        assert _parse_line_structs("<a_x 1><b_x 2><b_x 3>: ", ["a_x", "b_x"]) == {"a_x": "1", "b_x": "2><b_x 3"}

    @staticmethod
    @pytest.mark.parametrize(
        ("prefix", "struct_attrs"),
        [
            # Not an attribute of struct_attrs
            ("<c_x 1>: ", ["a_x", "b_x"]),
            # Not in the order of struct_attrs, after an attribute without a value
            ("<b_x><a_x 1>: ", ["a_x", "b_x"]),
            ("<a_x><a_x 1>: ", ["a_x"]),
            # Not ending in `>: `
            ("<a_x 1>", ["a_x"]),
        ],
    )
    def test_invalid(prefix: str, struct_attrs: list[str]) -> None:
        """Test that a prefix that does not match `struct_attrs` raises `ValueError`."""
        with pytest.raises(ValueError, match="Invalid PrintStructures prefix"):
            _parse_line_structs(prefix, struct_attrs)


class TestSplitWord:
    """Tests for `_split_word`."""

    @staticmethod
    @pytest.mark.parametrize(
        ("word", "expected"),
        [
            (f"a{AS}b", ([], f"a{AS}b", [])),
            ("", ([], "", [])),
            (
                f"{SD}<s>{SD}{SD}<s_id 1 > 2>{SD}a{AS}b{SD}</s_id>{SD}{SD}</s>{SD}",
                (["<s>", "<s_id 1 > 2>"], f"a{AS}b", ["</s_id>", "</s>"]),
            ),
            # Values with tags and slashes
            (f"{SD}<s>{SD}<a>/</b>{SD}</s>{SD}", (["<s>"], "<a>/</b>", ["</s>"])),
            # Only closing tags, with an empty value
            (f"{SD}</s>{SD}", ([], "", ["</s>"])),
        ],
    )
    def test_split_word(word: str, expected: tuple) -> None:
        """Test splitting a word into its opening tags, values and closing tags."""
        assert _split_word(word) == expected

    @staticmethod
    @pytest.mark.parametrize(
        "word",
        [
            # An unpaired delimiter
            f"{SD}<s>a",
            # Values before an opening tag or after a closing tag
            f"a{SD}<s>{SD}b",
            f"a{SD}</s>{SD}b",
            # An opening tag after a closing tag
            f"{SD}</s>{SD}{SD}<s>{SD}a",
        ],
    )
    def test_invalid(word: str) -> None:
        """Test that a word whose tags are not delimited correctly raises `ValueError`."""
        with pytest.raises(ValueError, match="Invalid structure tags"):
            _split_word(word)


class TestParseTokens:
    """Tests for `_parse_tokens`."""

    @staticmethod
    def test_special_characters() -> None:
        """Test values with spaces, slashes, `<` and `>`, also in a structural attribute value."""
        words = [
            f"{SD}<sentence>{SD}{SD}<sentence_id s1 > x>{SD}New York{AS}N N",
            f"and/or{AS}C/C",
            f"<b>{AS}x<y{SD}</sentence_id>{SD}{SD}</sentence>{SD}",
        ]
        tokens, _ = _parse_tokens(words, ["word", "pos"], {"sentence", "sentence_id"}, set())
        assert tokens == [
            {
                "word": "New York",
                "attributes": {"pos": "N N"},
                "structs": {"open": [{"sentence": {"id": "s1 > x"}}]},
            },
            {"word": "and/or", "attributes": {"pos": "C/C"}},
            {"word": "<b>", "attributes": {"pos": "x<y"}, "structs": {"close": ["sentence"]}},
        ]

    @staticmethod
    def test_structures_not_shown() -> None:
        """Test that the tags of structures in neither `s_attrs` nor `limit_s_attrs` are ignored."""
        words = [f"{SD}<p>{SD}{SD}<s>{SD}a{SD}</s>{SD}{SD}</p>{SD}"]
        tokens, boundaries = _parse_tokens(words, ["word"], {"s"}, set())
        assert tokens == [{"word": "a", "attributes": {}, "structs": {"open": [{"s": {}}], "close": ["s"]}}]
        assert [(boundary.starts, boundary.ends) for boundary in boundaries] == [(frozenset(), frozenset())]

    @staticmethod
    def test_closing_tags() -> None:
        """Test that closing tags are deduplicated by the part before the underscore, keeping the last."""
        words = [f"a{SD}</s_id>{SD}{SD}</p>{SD}{SD}</s>{SD}"]
        tokens, _ = _parse_tokens(words, ["word"], {"s", "s_id", "p"}, set())
        assert tokens[0]["structs"] == {"close": ["p", "s"]}

    @staticmethod
    def test_limit_boundaries() -> None:
        """Test the context limit boundaries, under the exact names of the structural attributes."""
        words = [f"{SD}<s_id 1>{SD}a", f"b{SD}</s_id>{SD}"]
        tokens, boundaries = _parse_tokens(words, ["word"], set(), {"s_id"})
        assert tokens == [{"word": "a", "attributes": {}}, {"word": "b", "attributes": {}}]
        assert [(boundary.starts, boundary.ends) for boundary in boundaries] == [
            (frozenset({"s_id"}), frozenset()),
            (frozenset(), frozenset({"s_id"})),
        ]

    @staticmethod
    def test_undefined_value() -> None:
        """Test that the value `__UNDEF__` becomes `None`."""
        tokens, _ = _parse_tokens([f"a{AS}__UNDEF__"], ["word", "lemma"], set(), set())
        assert tokens == [{"word": "a", "attributes": {"lemma": None}}]

    @staticmethod
    @pytest.mark.parametrize(
        ("words", "s_attrs"),
        [
            # Too few or too many values
            ([f"a{AS}b"], set()),
            ([f"a{AS}b{AS}c{AS}d"], set()),
            # A structure with values but no attribute name
            ([f"{SD}<line 1>{SD}a{AS}b{AS}c"], {"line"}),
        ],
    )
    def test_invalid(words: list[str], s_attrs: set[str]) -> None:
        """Test that a word that cannot be parsed raises `ValueError`."""
        with pytest.raises(ValueError):  # ruff: ignore[pytest-raises-too-broad]
            _parse_tokens(words, ["word", "lemma", "pos"], s_attrs, set())


class TestQueryParseLines:
    """Tests for `query_parse_lines`."""

    @staticmethod
    def test_parse_lines() -> None:
        """Test parsing lines with PrintStructures and an aligned line, also with no alignment found."""
        corpus = "src|tgt"
        params = ConcordanceParameters(
            corpora=[corpus], cqp_query=["[]"], attributes={"word", "lemma", "s"}, struct_attributes={"t_id", "s_id"}
        )
        attrs = {"src": {"p": ["word", "lemma"], "s": ["s", "s_id", "t_id"]}, "tgt": {"p": ["word"], "s": ["s"]}}
        lines = [
            TS.join(["        5: <s_id 1><t_id 2>: ", f"{SD}<s>{SD}a{AS}A", LD, f"b{AS}B", RD, f"c{AS}C{SD}</s>{SD}"]),
            f"-->tgt: {SD}<s>{SD}x{TS}y{SD}</s>{SD}",
            TS.join(["        9: <s_id 3><t_id 2>: ", LD, f"{SD}<s>{SD}d{AS}D{SD}</s>{SD}", RD]),
            "-->tgt: (no alignment found)",
        ]
        kwic = query_parse_lines(params, corpus, lines, attrs)
        assert kwic == [
            {
                "corpus": corpus,
                "matches": [{"start": 1, "end": 2, "position": 5}],
                "structs": {"s_id": "1", "t_id": "2"},
                "tokens": [
                    {"word": "a", "attributes": {"lemma": "A"}, "structs": {"open": [{"s": {}}]}},
                    {"word": "b", "attributes": {"lemma": "B"}},
                    {"word": "c", "attributes": {"lemma": "C"}, "structs": {"close": ["s"]}},
                ],
                "aligned": {
                    "tgt": [
                        {"word": "x", "attributes": {}, "structs": {"open": [{"s": {}}]}},
                        {"word": "y", "attributes": {}, "structs": {"close": ["s"]}},
                    ]
                },
            },
            {
                "corpus": corpus,
                "matches": [{"start": 0, "end": 1, "position": 9}],
                "structs": {"s_id": "3", "t_id": "2"},
                "tokens": [
                    {"word": "d", "attributes": {"lemma": "D"}, "structs": {"open": [{"s": {}}], "close": ["s"]}},
                ],
            },
        ]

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
            TS.join(["1: ", f"{SD}<line 1>{SD}a1", LD, f"a2{SD}</line>{SD}", RD]),
            "-->tgt: x1",
            TS.join(["5: ", "b1", LD, "b2", RD, "b3"]),
            "-->tgt: y1",
            TS.join(["9: ", f"{SD}<line 2>{SD}c1", LD, f"c2{SD}</line>{SD}", RD]),
            "-->tgt: z1",
        ]
        kwic = query_parse_lines(params, corpus, lines, attrs)
        assert len(kwic) == 1
        assert [token["word"] for token in kwic[0]["tokens"]] == ["b1", "b2", "b3"]
        assert kwic[0]["aligned"] == {"tgt": [{"word": "y1", "attributes": {}}]}

    @staticmethod
    def test_skipped_lines_warning(caplog: pytest.LogCaptureFixture) -> None:
        """Test that the lines that cannot be parsed are skipped and logged in a single, truncated warning."""
        corpus = "src"
        params = ConcordanceParameters(corpora=[corpus], cqp_query=["[]"], attributes={"word"})
        attrs = {"src": {"p": ["word"], "s": ["s"]}}
        lines = [
            # A structure tag without its closing delimiter, in a long word
            TS.join(["1: ", f"{'x' * 1000}{SD}<s>", LD, "a", RD]),
            TS.join(["5: ", "b", LD, "c", RD]),
            # More values than positional attributes
            TS.join(["9: ", "d", LD, f"e{AS}E", RD]),
        ]
        kwic = query_parse_lines(params, corpus, lines, attrs)
        assert [row["matches"][0]["position"] for row in kwic] == [5]
        warnings = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert warnings[0].startswith(
            "Skipped 2 concordance lines of src that cannot be parsed, the first of src at position 1:"
        )
        # The error message with the word is truncated
        assert "x" * 200 not in warnings[0]
