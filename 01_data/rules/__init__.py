"""Multi-variant Sudoku rules registry, prompts, and constraint validator."""

from rules.prompts import build_llm_messages, render_rule_prompt
from rules.registry import (
    DEFAULT_RULE_FAMILIES,
    EDGE_CHANNEL_NAMES,
    HYPER_WINDOWS,
    OOD_RULE_COMBO,
    RULE_ORDER,
    RULE_SPECS,
    CompiledRules,
    RuleSpec,
    compile_rule_graph,
    decode_rule_mask,
    encode_rule_mask,
    normalize_rule_ids,
    rule_ids_to_key,
    rule_key_to_ids,
)
from rules.validator import (
    RuleConflict,
    check_clues_preserved,
    find_rule_conflicts,
    is_valid_solution,
)

__all__ = [
    "CompiledRules",
    "DEFAULT_RULE_FAMILIES",
    "EDGE_CHANNEL_NAMES",
    "HYPER_WINDOWS",
    "OOD_RULE_COMBO",
    "RULE_ORDER",
    "RULE_SPECS",
    "RuleConflict",
    "RuleSpec",
    "build_llm_messages",
    "check_clues_preserved",
    "compile_rule_graph",
    "decode_rule_mask",
    "encode_rule_mask",
    "find_rule_conflicts",
    "is_valid_solution",
    "normalize_rule_ids",
    "render_rule_prompt",
    "rule_ids_to_key",
    "rule_key_to_ids",
]
