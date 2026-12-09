"""Canonical rule descriptions and OpenAI-compatible prompt builders for LLMs."""

from __future__ import annotations

from collections.abc import Iterable

from rules.registry import RULE_SPECS, normalize_rule_ids, rule_ids_to_key

VALID_PROMPT_STYLES: tuple[str, ...] = ("standard", "cot", "compact")


def _clean_puzzle(puzzle: str) -> str:
    cleaned = "".join(puzzle.split()).replace(".", "0")
    if len(cleaned) != 81 or any(ch not in "0123456789" for ch in cleaned):
        raise ValueError(
            "Puzzle must contain exactly 81 characters in '0'-'9' (or '.' for blanks)."
        )
    return cleaned


def _format_grid_9x9(puzzle: str) -> str:
    rows = []
    for r in range(9):
        chunk = puzzle[r * 9 : (r + 1) * 9].replace("0", ".")
        rows.append(f"{chunk[0:3]} {chunk[3:6]} {chunk[6:9]}")
    return "\n".join(rows)


def render_rule_prompt(rule_ids: Iterable[str] | str) -> str:
    """Render an unambiguous natural-language specification of all active Sudoku rules."""
    normalized = normalize_rule_ids(rule_ids)
    lines = [
        f"Active rule set ({rule_ids_to_key(normalized)}):",
    ]
    for idx, rule_id in enumerate(normalized, start=1):
        spec = RULE_SPECS[rule_id]
        lines.append(f"{idx}. {spec.prompt_instruction}")
    lines.append(
        "Preserve all given non-zero clues exactly and fill every blank ('0' or '.') with 1-9."
    )
    return "\n".join(lines)


def build_llm_messages(
    puzzle: str,
    rule_ids: Iterable[str] | str,
    style: str = "standard",
) -> list[dict[str, str]]:
    """Build chat messages (system + user) for evaluating an LLM on a rule-conditioned puzzle."""
    if style not in VALID_PROMPT_STYLES:
        raise ValueError(
            f"Unknown prompt style {style!r}. Expected one of {VALID_PROMPT_STYLES}."
        )

    cleaned = _clean_puzzle(puzzle)
    rules_text = render_rule_prompt(rule_ids)

    if style == "compact":
        system_msg = (
            "You are an expert Sudoku solver. Follow every active constraint strictly. "
            "Output ONLY the solved 81-digit string (digits 1-9, row-major) with no extra text."
        )
        user_msg = (
            f"{rules_text}\n\n"
            f"Puzzle (81 chars, 0=blank):\n{cleaned}\n\n"
            "Solution (81 digits):"
        )
        return [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]

    grid_view = _format_grid_9x9(cleaned)

    if style == "cot":
        system_msg = (
            "You are an expert variant Sudoku solver. Reason carefully step by step while "
            "respecting every active rule. At the very end of your response, provide the final "
            "solved 81-digit row-major string inside a markdown code block."
        )
        user_msg = (
            f"{rules_text}\n\n"
            f"Puzzle (9x9, '.' = blank):\n{grid_view}\n\n"
            f"Puzzle (81-char row-major, '0' = blank):\n{cleaned}\n\n"
            "Solve the puzzle step by step, then output the final 81-digit solution "
            "inside ```text ... ```."
        )
        return [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]

    # style == "standard"
    system_msg = (
        "You are an expert variant Sudoku solver. Follow every listed constraint strictly. "
        "Return ONLY the final solved 81-digit string (digits 1-9, row-major, no commentary)."
    )
    user_msg = (
        f"{rules_text}\n\n"
        f"Puzzle (9x9, '.' = blank):\n{grid_view}\n\n"
        f"Puzzle (81-char row-major, '0' = blank):\n{cleaned}\n\n"
        "Respond with ONLY the 81-digit solved grid:"
    )
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]
