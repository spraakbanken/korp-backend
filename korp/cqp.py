"""CQP query processing, parsing, and optimization."""

from __future__ import annotations

import re
import secrets
from collections import defaultdict
from collections.abc import Sequence
from enum import Enum
from typing import TypedDict

from korp import utils

# Special symbols used when parsing CQP results; should not appear in corpus data
END_OF_LINE = "-::-EOL-::-"
# The delimiters of the match in KWIC rows: the control characters STX (start of text) and ETX (end of text), which
# cannot occur in corpora encoded with `cwb-encode -C` and which Sparv removes from the source text by default
LEFT_DELIM = "\x02"
RIGHT_DELIM = "\x03"

# The separators in KWIC rows, set with the CQP options `AttributeSeparator` (CWB 3.4.18), `TokenSeparator` (3.4.24)
# and `StructureDelimiter` (3.4.25): the ASCII information separators US (unit separator), RS (record separator) and
# GS (group separator). Like the match delimiters, they cannot occur in corpora encoded with `cwb-encode -C`, and Sparv
# removes them by default. (TAB would not do, as `cwb-encode` keeps it in structural attribute values.)
#
# The separators and the match delimiters may be longer than one character, but they must meet these constraints:
# - They are all distinct, and none of them contains another.
# - They contain no spaces, `<`, `>` or `:`, which occur in the output of CQP around them, and no CR or LF.
# - They contain no `'`, which would end the quoted value in the CQP command `set`, and no backslash, which CQP treats
#   as an escape character.
#
# `str.splitlines` splits on RS and GS (and FS), so it must not be used on the output.
ATTRIBUTE_SEPARATOR = "\x1f"
TOKEN_SEPARATOR = "\x1e"
STRUCTURE_DELIMITER = "\x1d"

# The oldest version of CQP that Korp supports: the first with all the separator options above
MIN_CQP_VERSION = (3, 4, 25)

UNDEF_VALUE = "__UNDEF__"


class CQPError(Exception):
    """Custom exception for CQP errors."""


class MissingQueryAttributeError(CQPError):
    """A CQP search references an attribute or structure absent from the corpus."""


class CQPParams(TypedDict, total=False):
    """TypedDict for CQP parameters."""
    within: str | None
    cut: int | None
    expand: str | None


def translate_undef(s: str | None) -> str | None:
    """Translate '__UNDEF__' to None.

    '__UNDEF__' can be used in corpora to represent undefined values.

    Args:
        s: The input string.

    Returns:
        `None` if the input string is '__UNDEF__', otherwise the original string.
    """
    return None if s == UNDEF_VALUE else s


def parse_within(within: Sequence[str] | None, default_within: str | None = None) -> dict[str, str | None]:
    """Parse 'within' parameter into a dictionary mapping corpora to within values.

    Args:
        within: A sequence of 'CORPUS:WITHIN' pairs.
        default_within: The default within value to use for corpora not specified in the 'within' parameter.

    Returns:
        A dictionary mapping corpus names to their respective within values.

    Raises:
        ValueError: If the 'within' parameter is malformed.
    """
    within_dict = defaultdict(lambda: default_within)
    within = within or []

    for pair in within:
        if ":" not in pair:
            raise ValueError("Malformed value for key 'within'.")
        corpus, within_value = pair.split(":", 1)
        within_dict[utils.normalize_corpus_id(corpus)] = within_value
    return within_dict


def parse_cqp(cqp: str) -> tuple[list[str], bool]:
    """Try to parse a CQP query, returning identified tokens and a boolean indicating partial failure if True.

    This is used by the query optimizer, and by free-order searches.

    Args:
        cqp: The CQP query string.

    Returns:
        A tuple containing:
            - A list of strings representing the identified tokens.
            - A boolean indicating whether the parsing was only partially successful.
    """
    cqp_len = len(cqp)
    sections: list[list[int]] = []
    last_start = 0
    in_bracket = False
    in_quote = False
    escaping = False
    quote_type = ""

    for i, c in enumerate(cqp):
        # Handle escape sequences (only relevant inside quotes)
        if escaping:
            escaping = False
            continue

        if in_quote:
            if c == "\\":
                escaping = True
            elif c == quote_type:
                if i + 1 < cqp_len and cqp[i + 1] == quote_type:
                    # Quote escaped by doubling
                    escaping = True
                else:
                    # End of a quote
                    in_quote = False
                    if not in_bracket:
                        sections.append([last_start, i])
            # Ignore syntax characters inside quotes
            continue

        # Outside quotes
        if c in "'\"":
            # Beginning of a quote
            in_quote = True
            quote_type = c
            if not in_bracket:
                last_start = i
        elif c == "[":
            if in_bracket:
                return [], True
            # Beginning of a token
            last_start = i
            in_bracket = True
            if i + 1 < cqp_len and cqp[i + 1] == ":":
                # Zero-width assertions cannot be handled by TAB or MU queries.
                return [], True
        elif c == "]":
            if in_bracket:
                # End of a token
                sections.append([last_start, i])
                in_bracket = False

    # Build token list and detect non-token content ("rest") between sections
    sections.append([cqp_len, cqp_len])
    tokens: list[str] = []
    has_pending_content = in_quote or in_bracket
    prev_end = -1

    for start, section_end in sections:
        end = section_end
        if cqp[prev_end + 1 : start].strip():
            has_pending_content = True
        if start == cqp_len:
            break
        # Include case/diacritic flags following quoted shorthand patterns, e.g. `"cat" %cd`.
        if cqp[start] in "\"'" and (flags := re.match(r"\s*%[cdl]+", cqp[end + 1 :])):
            end += flags.end()
        # Include quantifiers following a token, e.g. `[]{2,5}` or `[pos="NN"]+`.
        if suffix := re.match(r"\s*(?:[?*+]|\{\s*\d*\s*(?:,\s*\d*\s*)?\})", cqp[end + 1 :]):
            end += suffix.end()
        prev_end = end
        tokens.append(cqp[start : end + 1])

    return tokens, has_pending_content


def make_cqp(cqp: str, within: str | None = None, cut: int | None = None, expand: str | None = None) -> str:
    """Combine CQP query and extra options into a single CQP query string.

    Args:
        cqp: The CQP query string.
        within: The 'within' option.
        cut: The 'cut' option.
        expand: The 'expand' option.

    Returns:
        The combined CQP query string with options appended, and terminated with a semicolon.
    """
    parts = [cqp]
    if within:
        parts.append(f"within {within}")
    if cut:
        parts.append(f"cut {cut}")
    if expand:
        parts.append(f"expand {expand}")
    return " ".join(parts) + ";"


def make_query(cqp: str | list[str]) -> list[str]:
    """Create web-safe commands for a CQP query.

    This wraps the CQP query with commands to enable and disable query lock mode. This prevents execution of arbitrary
    commands, allowing only queries to be executed.

    Args:
        cqp: The CQP query string or list of CQP query strings. Each string must be terminated with a semicolon.

    Returns:
        A list of CQP commands with query lock enabled.
    """
    querylock = secrets.randbelow(9 * 10**8) + 10**8
    if isinstance(cqp, str):
        cqp = [cqp]
    return [f"set QueryLock {querylock};", *cqp, f"unlock {querylock};"]


# Patterns for wildcard/repetition parsing in optimize_query
_RE_WILDCARD = re.compile(r"\[\s*\]\s*(.*)", re.DOTALL)
_RE_WILDCARD_RANGE = re.compile(r"\{\s*(\d*)\s*,\s*(\d*)\s*\}$")
_RE_WILDCARD_EXACT = re.compile(r"\{\s*(\d+)\s*\}$")
_RE_REPETITION = re.compile(r"(?:[?*+]|\{[^{}]*\})$")


def _parse_wildcard_repeat(token: str) -> tuple[int, int | None] | None:
    """Parse repetition counts from a wildcard token like `[]{2,5}`.

    Args:
        token: A wildcard token string, optionally followed by a repetition operator.

    Returns:
        A (min, max) tuple, with max=None for unbounded repetition, or None for an invalid token.
    """
    match = _RE_WILDCARD.fullmatch(token)
    if match is None:
        return None
    suffix = match.group(1)
    if not suffix:
        return 1, 1
    if suffix in {"?", "*", "+"}:
        return (1 if suffix == "+" else 0), (1 if suffix == "?" else None)
    if m := _RE_WILDCARD_RANGE.fullmatch(suffix):
        if not (m.group(1) or m.group(2)):
            return None
        lower = int(m.group(1) or 0)
        upper = int(m.group(2)) if m.group(2) else None
        return (lower, upper) if upper is None or lower <= upper else None
    if m := _RE_WILDCARD_EXACT.fullmatch(suffix):
        n = int(m.group(1))
        return n, n
    return None


def _make_tab_query(tokens: list[str]) -> str | None:
    """Convert an ordered sequence with fixed internal gaps to a TAB query, if possible.

    TAB supports individual token patterns, but not optional or repeated patterns or token-level alternatives. Boolean
    alternatives inside a token pattern are allowed. Wildcard repetitions can represent gaps, but TAB commits to the
    first matching intermediate token without backtracking. With variable gaps, this can miss matches that an ordinary
    CQP query would find. This function therefore accepts only fixed-size internal gaps, combines consecutive gaps, and
    rejects leading and trailing wildcards. It requires at least one token pattern.

    TAB returns full match spans (unlike MU). It does not support labels, target markers, or different matching
    strategies. The caller must ensure that the parsed sequence contains no unsupported surrounding syntax.

    Returns:
        A TAB query, or None if the sequence cannot be safely converted.
    """
    parts: list[str] = []
    gap = 0
    token_count = 0
    for token in tokens:
        if _RE_WILDCARD.fullmatch(token):
            repeat = _parse_wildcard_repeat(token)
            if token_count == 0 or repeat is None or repeat[0] != repeat[1]:
                return None
            gap += repeat[0]
        elif _RE_REPETITION.search(token):
            return None
        else:
            if gap:
                parts.append(f"{{{gap}}}")
                gap = 0
            parts.append(token)
            token_count += 1
    if token_count == 0 or _RE_WILDCARD.fullmatch(tokens[-1]):
        return None
    return "TAB " + " ".join(parts)


class QueryOptimizeResult(Enum):
    """Result codes for query optimization."""

    SUCCESS = 0
    """Optimization successful; the query was transformed into a TAB or MU query."""

    NOT_NEEDED = 1
    """Optimization not needed for the requested query and result mode."""

    NOT_POSSIBLE = 2
    """Optimization not possible; the query contains constructs that prevent optimization (e.g., repetition of
    non-wildcards)."""


def optimize_query(
    cqp: str, cqp_params: CQPParams, find_match: bool = True, expand: bool = True, free_order: bool = False
) -> tuple[QueryOptimizeResult, list[str]]:
    """Optimize simple queries using TAB or MU queries.

    Ordered queries with fixed gaps use TAB when full match spans are requested, with or without `within`. Other
    supported queries use MU as a candidate filter followed by re-matching, or directly for free-order and first-token
    searches. MU requires `within`. Leading and trailing wildcards are retained through re-matching.

    Args:
        cqp: The CQP query string.
        cqp_params: Additional CQP parameters (within, cut, expand).
        find_match: Whether to mark all matching words in the result (not just the first).
        expand: Whether to expand the query.
        free_order: Whether the query is a free-order search.

    Returns:
        A tuple containing:
        - A QueryOptimizeResult indicating the optimization outcome.
        - A list of strings representing the optimized query.

    Raises:
        CQPError: If the query cannot be optimized due to unsupported constructs.
    """
    tokens, rest = parse_cqp(cqp)
    within = cqp_params.get("within")
    fallback_query = make_query(make_cqp(cqp, **cqp_params))

    # TAB commits to intermediate matches without backtracking, so only fixed gaps are safe here.
    # It returns full spans directly, but does not support inline cut or first-token results.
    if (
        find_match
        and not free_order
        and not rest
        and not cqp_params.get("cut")
        and (tab_query := _make_tab_query(tokens))
    ):
        return QueryOptimizeResult.SUCCESS, make_query(make_cqp(tab_query, **cqp_params))

    if any(_RE_WILDCARD.fullmatch(token) and _parse_wildcard_repeat(token) is None for token in tokens):
        return QueryOptimizeResult.NOT_POSSIBLE, fallback_query

    leading_wildcards = False

    if free_order:
        # Don't allow wildcards in free-order queries
        if any(_RE_WILDCARD.fullmatch(token) for token in tokens):
            raise CQPError("Wildcards not allowed in free-order queries.")

        # Don't allow distance-based within values in free-order queries (e.g. "5 sentence")
        if within and re.match(r"^\d+ ", within):
            raise CQPError("Distance-based 'within' values not allowed in free-order queries.")
    else:
        # Strip leading and trailing wildcards since they only slow things down
        start = 0
        while start < len(tokens) and _RE_WILDCARD.fullmatch(tokens[start]):
            leading_wildcards = True
            start += 1
        end = len(tokens)
        while end > start and _RE_WILDCARD.fullmatch(tokens[end - 1]):
            end -= 1
        tokens = tokens[start:end]

    if not tokens or (len(tokens) == 1 and not leading_wildcards):
        # Query doesn't benefit from optimization
        return QueryOptimizeResult.NOT_NEEDED, fallback_query
    if rest or not within:
        # Couldn't optimize this query
        return QueryOptimizeResult.NOT_POSSIBLE, fallback_query

    # Build the MU command
    mu_parts: list[str] = ["MU"]
    wildcards: dict[int, tuple[int, int | None]] = {}

    for i, token in enumerate(tokens[:-1]):
        if _RE_WILDCARD.fullmatch(token):
            repeat = _parse_wildcard_repeat(token)
            if repeat is None:
                return QueryOptimizeResult.NOT_POSSIBLE, fallback_query
            wildcards[i] = repeat
            continue
        if _RE_REPETITION.search(token):
            # Repetition for anything other than wildcards can't be optimized
            return QueryOptimizeResult.NOT_POSSIBLE, fallback_query
        mu_parts.append(f"(meet {token}")

    if _RE_REPETITION.search(tokens[-1]):
        return QueryOptimizeResult.NOT_POSSIBLE, fallback_query

    mu_parts.append(tokens[-1])

    # Build closing parts with distance constraints (reverse order)
    wc_min = 1
    wc_max: int | None = 1
    for i in range(len(tokens) - 2, -1, -1):
        if i in wildcards:
            lower, upper = wildcards[i]
            wc_min += lower
            wc_max = wc_max + upper if wc_max is not None and upper is not None else None
            continue
        if i + 1 in wildcards:
            mu_parts.append(f"{within})" if wc_max is None else f"{wc_min} {wc_max})")
            wc_min = wc_max = 1
        elif free_order:
            mu_parts.append(f"{within})")
        else:
            mu_parts.append("1 1)")

    mu_cmd = " ".join(mu_parts)
    cmd: list[str] = []

    if find_match and not free_order:
        # MU searches only highlight the first keyword of each hit. To highlight all keywords we need to
        # do a new non-optimized search within the results, and to be able to do that we first need to expand the rows.
        # Most of the time we only need to expand to the right, except for when leading wildcards are used.
        direction = "expand to" if leading_wildcards else "expand right to"
        cmd.extend([*make_query(f"{mu_cmd} {direction} {within};"), "Last;", *fallback_query])
    elif expand or free_order:
        cmd.extend(make_query(f"{mu_cmd} expand to {within};"))
    else:
        cmd.extend(make_query(f"{mu_cmd};"))

    return QueryOptimizeResult.SUCCESS, cmd
