"""Multi-variant Sudoku board utilities, solver, and unique puzzle generator."""

from solver_generator.board import (
    DIFFICULTY_ORDER,
    DIFFICULTY_TO_ID,
    apply_rule_preserving_symmetry,
    array_to_grid,
    canonical_solution_hash,
    compute_candidates,
    grid_to_array,
    normalize_grid_str,
)
from solver_generator.generator import (
    GeneratedPuzzle,
    generate_complete_grid,
    generate_puzzle,
)
from solver_generator.solver import (
    SolveResult,
    classify_difficulty,
    count_solutions,
    solve_logic_only,
    solve_with_trace,
)

__all__ = [
    "DIFFICULTY_ORDER",
    "DIFFICULTY_TO_ID",
    "GeneratedPuzzle",
    "SolveResult",
    "apply_rule_preserving_symmetry",
    "array_to_grid",
    "canonical_solution_hash",
    "classify_difficulty",
    "compute_candidates",
    "count_solutions",
    "generate_complete_grid",
    "generate_puzzle",
    "grid_to_array",
    "normalize_grid_str",
    "solve_logic_only",
    "solve_with_trace",
]
