"""Unit tests for combined context values in `korp.api.routers.concordance`."""

import pytest

from korp.api.routers.concordance import (
    ConcordanceParameters,
    ContextLimit,
    _apply_context_limits,  # ruff: ignore[import-private-name]
    _available_context,  # ruff: ignore[import-private-name]
    _LimitBoundaries,  # ruff: ignore[import-private-name]
    _remove_positional_attributes,  # ruff: ignore[import-private-name]
    query_parse_lines,
    split_context,
)
from korp.cqp import LEFT_DELIM, RIGHT_DELIM, STRUCTURE_DELIMITER, TOKEN_SEPARATOR

SD = STRUCTURE_DELIMITER
TS = TOKEN_SEPARATOR

# Corpus position of the match in the KWIC rows, which trimming should not change
POSITION = 100


class TestSplitContext:
    """Tests for `split_context`."""

    @staticmethod
    @pytest.mark.parametrize("value", ["10 words", "1 sentence", ""])
    def test_single_part(value: str) -> None:
        """Test that a single context part is returned as is, with no limits."""
        assert split_context(value) == (value, ())

    @staticmethod
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            # No part in words: the first part goes to CQP
            ("3 line/1 sentence", ("3 line", (ContextLimit(1, "sentence"),))),
            ("1 sentence/3 line", ("1 sentence", (ContextLimit(3, "line"),))),
            # The part in words goes to CQP, wherever it is
            (
                "2 sentence/30 words/1 paragraph",
                ("30 words", (ContextLimit(2, "sentence"), ContextLimit(1, "paragraph"))),
            ),
            # Whitespace around the slashes
            ("1 sentence / 10 words", ("10 words", (ContextLimit(1, "sentence"),))),
            # Only the smallest part of each unit is kept
            ("40 words/1 sentence/20 words", ("20 words", (ContextLimit(1, "sentence"),))),
            ("2 sentence/1 paragraph/1 sentence", ("1 sentence", (ContextLimit(1, "paragraph"),))),
            ("1 x/1 x/2 x/20 words/1 x", ("20 words", (ContextLimit(1, "x"),))),
            # Structural attribute names with underscores are kept as is
            ("3 line/1 sentence_id", ("3 line", (ContextLimit(1, "sentence_id"),))),
            ("1 text_section/3 line", ("1 text_section", (ContextLimit(3, "line"),))),
            ("2 sentence_id/1 sentence", ("2 sentence_id", (ContextLimit(1, "sentence"),))),
            # A unit starting with an underscore is kept as is
            ("1 sentence/1 _x", ("1 sentence", (ContextLimit(1, "_x"),))),
        ],
    )
    def test_combined(value: str, expected: tuple) -> None:
        """Test that the context part for CQP is chosen and the other parts are returned as limits."""
        assert split_context(value) == expected

    @staticmethod
    @pytest.mark.parametrize("unit", ["word", "Words", "WORD"])
    def test_word_unit_normalized(unit: str) -> None:
        """Test that word units are normalized to `words`."""
        assert split_context(f"1 sentence/5 {unit}/10 {unit}") == ("5 words", (ContextLimit(1, "sentence"),))

    @staticmethod
    @pytest.mark.parametrize("value", ["0 words/1 sentence", "1 paragraph/0 sentence", "0 sentence/1 paragraph"])
    def test_zero(value: str) -> None:
        """Test that a context part with a count of 0 gives `0 words` for CQP and no limits."""
        assert split_context(value) == ("0 words", ())

    @staticmethod
    # "0 words/10 chars": a count of 0 does not skip checking the other parts
    @pytest.mark.parametrize(
        "value",
        [
            "20 chars",
            "1 Character",
            "10 chars/1 sentence",
            "1 sentence/10 characters",
            "5 words/10 Char",
            "0 words/10 chars",
        ],
    )
    def test_character_unit_rejected(value: str) -> None:
        """Test that a context in characters is rejected."""
        with pytest.raises(ValueError, match="Character-based contexts are not supported"):
            split_context(value)


# The attributes of a corpus as returned by `CWB.read_attributes`
CORPUS_ATTRS = {"p": ["word", "lemma"], "s": ["text", "sentence"], "a": ["tgt"]}


class TestAvailableContext:
    """Tests for `_available_context` and `ConcordanceParameters.with_available_context`."""

    @staticmethod
    @pytest.mark.parametrize(
        ("cqp_context", "limits", "expected"),
        [
            # Units that the corpus has, and an empty context
            ("1 sentence", (), ("1 sentence", ())),
            ("10 Words", (), ("10 Words", ())),
            ("1 tgt", (), ("1 tgt", ())),
            ("", (), ("", ())),
            ("1 text", (ContextLimit(1, "nosuch"),), ("1 text", (ContextLimit(1, "nosuch"),))),
            # The first limit whose unit the corpus has replaces a missing unit
            ("1 nosuch", (ContextLimit(1, "sentence"),), ("1 sentence", ())),
            (
                "1 nosuch",
                (ContextLimit(2, "line"), ContextLimit(1, "sentence"), ContextLimit(1, "text")),
                ("1 sentence", (ContextLimit(2, "line"), ContextLimit(1, "text"))),
            ),
            # Without one, the fallback context; a positional attribute is not a context unit
            ("1 nosuch", (), ("10 words", ())),
            ("1 lemma", (ContextLimit(1, "line"),), ("10 words", (ContextLimit(1, "line"),))),
        ],
    )
    def test_available_context(cqp_context: str, limits: tuple[ContextLimit, ...], expected: tuple) -> None:
        """Test replacing a context unit that the corpus lacks."""
        assert _available_context(cqp_context, limits, CORPUS_ATTRS) == expected

    @staticmethod
    @pytest.mark.parametrize(
        ("context", "limits", "expected_context", "expected_limits"),
        [
            # A single value for both sides
            (
                ("1 nosuch",),
                ((ContextLimit(1, "sentence"),), (ContextLimit(1, "sentence"),)),
                ("1 sentence",),
                ((), ()),
            ),
            # Separate values for the left and right side
            (
                ("1 nosuch", "1 sentence"),
                ((ContextLimit(1, "text"),), ()),
                ("1 text", "1 sentence"),
                ((), ()),
            ),
            (("2 words", "1 nosuch"), ((), ()), ("2 words", "10 words"), ((), ())),
        ],
    )
    def test_with_available_context(
        context: tuple[str, ...],
        limits: tuple[tuple[ContextLimit, ...], tuple[ContextLimit, ...]],
        expected_context: tuple[str, ...],
        expected_limits: tuple,
    ) -> None:
        """Test that a copy of the parameters gets the replaced context only for the corpus."""
        params = ConcordanceParameters(corpora=["src", "other"], cqp_query=["[]"])
        params.context["src"] = params.context["other"] = context
        params.context_limits["src"] = params.context_limits["other"] = limits
        available = params.with_available_context("src", CORPUS_ATTRS)
        assert available is not None
        assert available.context["src"] == expected_context
        assert available.context_limits["src"] == expected_limits
        assert available.context["other"] == params.context["other"] == context
        assert available.context_limits["other"] == params.context_limits["other"] == limits
        assert params.context["src"] == context
        assert params.context_limits["src"] == limits

    @staticmethod
    @pytest.mark.parametrize("context", [(), ("1 sentence",), ("1 tgt", "5 words")])
    def test_with_available_context_unchanged(context: tuple[str, ...]) -> None:
        """Test that no copy is returned if the corpus has the context units for CQP."""
        params = ConcordanceParameters(corpora=["src"], cqp_query=["[]"])
        params.context["src"] = context
        params.context_limits["src"] = ((ContextLimit(1, "nosuch"),), ())
        assert params.with_available_context("src", CORPUS_ATTRS) is None


def _token(word: str, open_structs: tuple[str, ...] = (), close_structs: tuple[str, ...] = ()) -> dict:
    """Return a parsed token for `word`, with structures opening and closing at it."""
    token: dict = {"word": word, "attributes": {}}
    structs: dict = {}
    if open_structs:
        structs["open"] = [{struct: {}} for struct in open_structs]
    if close_structs:
        structs["close"] = list(close_structs)
    if structs:
        token["structs"] = structs
    return token


def _row() -> list[dict]:
    """Return the tokens of a KWIC row with three sentences in two paragraphs.

    The words are "pXsYwZ" for word Z in sentence Y in paragraph X. The first paragraph starts before the row.
    """
    return [
        _token("p1s1w1", ("sentence",)),
        _token("p1s1w2"),
        _token("p1s1w3", (), ("sentence",)),
        _token("p1s2w1", ("sentence",)),
        _token("p1s2w2"),
        _token("p1s2w3"),
        _token("p1s2w4", (), ("sentence", "paragraph")),
        _token("p2s3w1", ("paragraph", "sentence")),
        _token("p2s3w2", (), ("sentence",)),
    ]


# The words of `_row()`
ROW_WORDS = [token["word"] for token in _row()]


def _apply(tokens: list[dict], match: dict[str, int], left: tuple, right: tuple) -> tuple[list[dict], dict[str, int]]:
    """Apply limits `left` and `right` to `tokens`, using the structure boundaries in the tokens as limit boundaries.

    The tokens give the end of a structural attribute whose name contains an underscore under the part before it, so
    the limit units must not contain underscores; `TestQueryParseLines` tests such units.

    Args:
        tokens: The tokens of the row.
        match: The match of the row, with `start` and `end` (exclusive) indices in `tokens`.
        left: The limits for the left context.
        right: The limits for the right context.

    Returns:
        A tuple of the trimmed tokens and the match with its indices adjusted to them.
    """
    boundaries = [
        _LimitBoundaries(
            frozenset(next(iter(tag)) for tag in token.get("structs", {}).get("open", ())),
            frozenset(token.get("structs", {}).get("close", ())),
        )
        for token in tokens
    ]
    return _apply_context_limits(tokens, boundaries, match, left, right)


def _trim(match: tuple[int, int], left: tuple, right: tuple) -> tuple[list[str], tuple[int, int]]:
    """Apply limits `left` and `right` to `_row()` with the match at token indices `match`.

    Returns:
        A tuple of the words of the trimmed row and the start and end of the match in it.
    """
    tokens, new_match = _apply(_row(), {"start": match[0], "end": match[1], "position": POSITION}, left, right)
    assert new_match["position"] == POSITION
    return [token["word"] for token in tokens], (new_match["start"], new_match["end"])


class TestApplyContextLimits:
    """Tests for `_apply_context_limits`."""

    @staticmethod
    def test_no_limits() -> None:
        """Test that no limits keep the row as is."""
        assert _trim((4, 5), (), ()) == (ROW_WORDS, (4, 5))

    @staticmethod
    def test_words() -> None:
        """Test limits in words."""
        assert _trim((4, 5), (ContextLimit(2, "words"),), (ContextLimit(1, "words"),)) == (
            ["p1s1w3", "p1s2w1", "p1s2w2", "p1s2w3"],
            (2, 3),
        )
        # Limits larger than the row
        assert _trim((4, 5), (ContextLimit(10, "words"),), (ContextLimit(10, "words"),)) == (ROW_WORDS, (4, 5))

    @staticmethod
    def test_one_sentence() -> None:
        """Test a limit of the match's own sentence."""
        limit = (ContextLimit(1, "sentence"),)
        assert _trim((4, 5), limit, limit) == (["p1s2w1", "p1s2w2", "p1s2w3", "p1s2w4"], (1, 2))

    @staticmethod
    def test_two_sentences() -> None:
        """Test a limit of two sentences, also when the second sentence on the left starts before the row."""
        limit = (ContextLimit(2, "sentence"),)
        assert _trim((4, 5), limit, limit) == (ROW_WORDS, (4, 5))
        assert _trim((1, 2), limit, limit) == (
            ["p1s1w1", "p1s1w2", "p1s1w3", "p1s2w1", "p1s2w2", "p1s2w3", "p1s2w4"],
            (1, 2),
        )

    @staticmethod
    def test_match_at_boundaries() -> None:
        """Test a match at the start and at the end of a sentence."""
        limit = (ContextLimit(1, "sentence"),)
        assert _trim((3, 4), limit, limit) == (["p1s2w1", "p1s2w2", "p1s2w3", "p1s2w4"], (0, 1))
        assert _trim((6, 7), limit, limit) == (["p1s2w1", "p1s2w2", "p1s2w3", "p1s2w4"], (3, 4))

    @staticmethod
    def test_match_crossing_boundary() -> None:
        """Test a match crossing a sentence boundary."""
        limit = (ContextLimit(1, "sentence"),)
        assert _trim((2, 4), limit, limit) == (
            ["p1s1w1", "p1s1w2", "p1s1w3", "p1s2w1", "p1s2w2", "p1s2w3", "p1s2w4"],
            (2, 4),
        )

    @staticmethod
    def test_absent_structure() -> None:
        """Test that a structure absent from the row has no effect."""
        limit = (ContextLimit(1, "line"),)
        assert _trim((4, 5), limit, limit) == (ROW_WORDS, (4, 5))

    @staticmethod
    def test_match_outside_structures() -> None:
        """Test that a match outside all structures of a limit gets 20 words of context, as in CQP."""
        # The match is between two lines, so the context is not cut to them; the row is shorter than 20 words
        tokens = [
            _token("y1"),
            _token("a1", ("line",)),
            _token("a2", (), ("line",)),
            _token("x1"),
            _token("x2"),
            _token("b1", ("line",)),
            _token("b2", (), ("line",)),
            _token("z1"),
        ]
        limit = (ContextLimit(1, "line"),)
        trimmed, match = _apply(tokens, {"start": 3, "end": 4}, limit, limit)
        assert (trimmed, match) == (tokens, {"start": 3, "end": 4})
        # 20 words on each side
        tokens = [_token(f"w{index}") for index in range(25)] + [_token("x", (), ("line",)), _token("y")]
        tokens += [_token("z", ("line",))] + [_token(f"v{index}") for index in range(25)]
        trimmed, match = _apply(tokens, {"start": 26, "end": 27}, limit, limit)
        assert [token["word"] for token in trimmed] == [token["word"] for token in tokens[6:47]]
        assert match == {"start": 20, "end": 21}
        # A boundary only on the left: 20 words also on the right
        tokens = [_token("x", (), ("line",))] + [_token(f"w{index}") for index in range(50)]
        trimmed, match = _apply(tokens, {"start": 25, "end": 26}, limit, limit)
        assert (trimmed, match) == (tokens[5:46], {"start": 20, "end": 21})
        # A boundary only on the right: 20 words also on the left
        tokens = [_token(f"w{index}") for index in range(30)] + [_token("z", ("line",))]
        tokens += [_token(f"v{index}") for index in range(20)]
        trimmed, match = _apply(tokens, {"start": 25, "end": 26}, limit, limit)
        assert (trimmed, match) == (tokens[5:46], {"start": 20, "end": 21})
        # A one-token line just before or just after the match
        words = [_token(f"w{index}") for index in range(30)]
        line = _token("x", ("line",), ("line",))
        tokens = [*words, line, _token("y"), *words]
        trimmed, match = _apply(tokens, {"start": 31, "end": 32}, limit, limit)
        assert (trimmed, match) == (tokens[11:52], {"start": 20, "end": 21})
        tokens = [*words, _token("y"), line, *words]
        trimmed, match = _apply(tokens, {"start": 30, "end": 31}, limit, limit)
        assert (trimmed, match) == (tokens[10:51], {"start": 20, "end": 21})

    @staticmethod
    def test_match_crossing_structure_end() -> None:
        """Test a match between a structure and a gap: each side uses its own end of the match, as in CQP."""
        tokens = [_token(f"w{index}") for index in range(60)]
        for start, end in ((0, 9), (40, 49)):
            tokens[start] = _token(f"w{start}", ("line",))
            tokens[end] = _token(f"w{end}", (), ("line",))
        limit = (ContextLimit(1, "line"),)
        # Starts within a line and ends in the gap: the line on the left, 20 words on the right
        trimmed, match = _apply(tokens, {"start": 8, "end": 12}, limit, limit)
        assert (trimmed, match) == (tokens[:32], {"start": 8, "end": 12})
        # Starts in the gap and ends within a line: 20 words on the left, the line on the right
        trimmed, match = _apply(tokens, {"start": 32, "end": 42}, limit, limit)
        assert (trimmed, match) == (tokens[12:50], {"start": 20, "end": 30})

    @staticmethod
    def test_structure_name_prefix() -> None:
        """Test that a limit uses only the boundaries of its own structure, not of one whose name it is a prefix of."""
        tokens = [_token(f"w{index}") for index in range(8)]
        tokens[1] = _token("w1", ("s",))
        tokens[3] = _token("w3", ("sentence",))
        tokens[4] = _token("w4", (), ("sentence",))
        tokens[6] = _token("w6", (), ("s",))
        limit = (ContextLimit(1, "s"),)
        trimmed, match = _apply(tokens, {"start": 4, "end": 5}, limit, limit)
        assert (trimmed, match) == (tokens[1:7], {"start": 3, "end": 4})

    @staticmethod
    def test_intersection() -> None:
        """Test that several limits give the context within all of them."""
        left = (ContextLimit(1, "paragraph"), ContextLimit(2, "sentence"), ContextLimit(2, "words"))
        right = (ContextLimit(2, "sentence"), ContextLimit(1, "paragraph"), ContextLimit(4, "words"))
        # Left: 2 words; right: paragraph
        assert _trim((4, 5), left, right) == (["p1s1w3", "p1s2w1", "p1s2w2", "p1s2w3", "p1s2w4"], (2, 3))
        # Left: all limits reach the start of the row; right: 4 words
        left = (ContextLimit(1, "paragraph"), ContextLimit(2, "sentence"), ContextLimit(5, "words"))
        assert _trim((1, 2), left, right) == (["p1s1w1", "p1s1w2", "p1s1w3", "p1s2w1", "p1s2w2", "p1s2w3"], (1, 2))


class TestRemovePositionalAttributes:
    """Tests for `_remove_positional_attributes`."""

    @staticmethod
    def test_remove_positional_attribute() -> None:
        """Test removing a positional attribute."""
        tokens = [{"word": "a", "attributes": {"lemma": "a", "pos": "DT"}}]
        _remove_positional_attributes(tokens, {"lemma"})
        assert tokens == [{"word": "a", "attributes": {"pos": "DT"}}]


class TestQueryParseLines:
    """Tests for context limits in `query_parse_lines`."""

    @staticmethod
    def test_aligned_not_limited() -> None:
        """Test that only the main row is trimmed and that the limit structures are shown in neither row."""
        corpus = "src|tgt"
        params = ConcordanceParameters(corpora=[corpus], cqp_query=["[]"])
        limits = (ContextLimit(1, "sentence"),)
        params.context_limits[corpus] = (limits, limits)
        attrs = {name: {"p": ["word"], "s": ["sentence"]} for name in ("src", "tgt")}
        lines = [
            TS.join(
                [
                    "5: ",
                    f"{SD}<sentence>{SD}a1",
                    f"a2{SD}</sentence>{SD}",
                    f"{SD}<sentence>{SD}b1",
                    LEFT_DELIM,
                    "b2",
                    RIGHT_DELIM,
                    f"b3{SD}</sentence>{SD}",
                    f"{SD}<sentence>{SD}c1{SD}</sentence>{SD}",
                ]
            ),
            "-->tgt: "
            + TS.join([f"{SD}<sentence>{SD}x1", f"x2{SD}</sentence>{SD}", f"{SD}<sentence>{SD}y1{SD}</sentence>{SD}"]),
        ]
        kwic = query_parse_lines(params, corpus, lines, attrs)
        assert len(kwic) == 1
        assert kwic[0]["tokens"] == [{"word": word, "attributes": {}} for word in ["b1", "b2", "b3"]]
        assert kwic[0]["matches"] == [{"start": 1, "end": 2, "position": 5}]
        assert kwic[0]["aligned"] == {"tgt": [{"word": word, "attributes": {}} for word in ["x1", "x2", "y1"]]}

    @staticmethod
    @pytest.mark.parametrize(
        ("corpus", "expected_aligned"),
        [("src", None), ("src|tgt", {"tgt": [{"word": word, "attributes": {}} for word in ["x1", "x2"]]})],
    )
    def test_aligned_corpus_not_paired(corpus: str, expected_aligned: dict | None) -> None:
        """Test skipping the lines of an aligned corpus not paired in `corpus` and ignoring a limit with it as unit."""
        params = ConcordanceParameters(corpora=[corpus], cqp_query=["[]"])
        limits = (ContextLimit(1, "other"),)
        params.context_limits[corpus] = (limits, limits)
        attrs = {name: {"p": ["word"], "s": []} for name in corpus.split("|")}
        lines = [
            TS.join(["5: ", "a1", LEFT_DELIM, "b1", RIGHT_DELIM, "c1"]),
            "-->tgt: " + TS.join(["x1", "x2"]),
            "-->other: " + TS.join(["y1", "y2"]),
        ]
        kwic = query_parse_lines(params, corpus, lines, attrs)
        assert len(kwic) == 1
        assert kwic[0]["tokens"] == [{"word": word, "attributes": {}} for word in ["a1", "b1", "c1"]]
        assert kwic[0].get("aligned") == expected_aligned

    @staticmethod
    def test_structure_name_with_underscore() -> None:
        """Test a limit structure whose name contains an underscore and starts with the name of a shown structure."""
        params = ConcordanceParameters(corpora=["src"], cqp_query=["[]"], attributes={"word", "line"})
        limits = (ContextLimit(1, "line_group"),)
        params.context_limits["src"] = (limits, limits)
        attrs = {"src": {"p": ["word"], "s": ["line", "line_group"]}}
        lines = [
            TS.join(
                [
                    "5: ",
                    f"{SD}<line_group>{SD}{SD}<line>{SD}a1{SD}</line>{SD}",
                    f"{SD}<line>{SD}b1{SD}</line>{SD}{SD}</line_group>{SD}",
                    f"{SD}<line_group>{SD}{SD}<line>{SD}c1",
                    LEFT_DELIM,
                    f"c2{SD}</line>{SD}",
                    RIGHT_DELIM,
                    f"{SD}<line>{SD}d1{SD}</line>{SD}{SD}</line_group>{SD}",
                    f"{SD}<line_group>{SD}{SD}<line>{SD}e1{SD}</line>{SD}{SD}</line_group>{SD}",
                ]
            )
        ]
        kwic = query_parse_lines(params, "src", lines, attrs)
        assert kwic[0]["tokens"] == [
            {"word": "c1", "attributes": {}, "structs": {"open": [{"line": {}}]}},
            {"word": "c2", "attributes": {}, "structs": {"close": ["line"]}},
            {"word": "d1", "attributes": {}, "structs": {"open": [{"line": {}}], "close": ["line"]}},
        ]
        assert kwic[0]["matches"] == [{"start": 1, "end": 2, "position": 5}]

    @staticmethod
    @pytest.mark.parametrize("requested", [False, True])
    def test_structural_attribute_with_values(requested: bool) -> None:
        """Test a limit unit that is a structural attribute with values, which are shown only if requested."""
        attributes = {"word", "sentence_id"} if requested else {"word"}
        params = ConcordanceParameters(corpora=["src"], cqp_query=["[]"], attributes=attributes)
        limits = (ContextLimit(1, "sentence_id"),)
        params.context_limits["src"] = (limits, limits)
        attrs = {"src": {"p": ["word"], "s": ["sentence", "sentence_id"]}}
        lines = [
            TS.join(
                [
                    "5: ",
                    f"{SD}<sentence_id s1>{SD}a1{SD}</sentence_id>{SD}",
                    f"{SD}<sentence_id s2>{SD}b1",
                    LEFT_DELIM,
                    "b2",
                    RIGHT_DELIM,
                    f"b3{SD}</sentence_id>{SD}",
                    f"{SD}<sentence_id s3>{SD}c1{SD}</sentence_id>{SD}",
                ]
            )
        ]
        kwic = query_parse_lines(params, "src", lines, attrs)
        expected = [{"word": word, "attributes": {}} for word in ["b1", "b2", "b3"]]
        if requested:
            expected[0]["structs"] = {"open": [{"sentence": {"id": "s2"}}]}
            expected[2]["structs"] = {"close": ["sentence"]}
        assert kwic[0]["tokens"] == expected
        assert kwic[0]["matches"] == [{"start": 1, "end": 2, "position": 5}]

    @staticmethod
    def test_structure_with_values_without_attribute_name() -> None:
        """Test a limit structure with values but no attribute name, such as `<line 2>`, which is not requested."""
        params = ConcordanceParameters(corpora=["src"], cqp_query=["[]"])
        limits = (ContextLimit(1, "line"),)
        params.context_limits["src"] = (limits, limits)
        attrs = {"src": {"p": ["word"], "s": ["line"]}}
        lines = [
            TS.join(
                [
                    "5: ",
                    f"{SD}<line 1>{SD}a1{SD}</line>{SD}",
                    f"{SD}<line 2>{SD}b1",
                    LEFT_DELIM,
                    "b2",
                    RIGHT_DELIM,
                    f"b3{SD}</line>{SD}",
                    f"{SD}<line 3>{SD}c1{SD}</line>{SD}",
                ]
            )
        ]
        kwic = query_parse_lines(params, "src", lines, attrs)
        assert kwic[0]["tokens"] == [{"word": word, "attributes": {}} for word in ["b1", "b2", "b3"]]
