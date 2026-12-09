"""Behavioral tests for rules registry, validator, board symmetries, solver, and generator."""

from __future__ import annotations

import random

import numpy as np
import pytest
from rules import (
    DEFAULT_RULE_FAMILIES,
    EDGE_CHANNEL_NAMES,
    HYPER_WINDOWS,
    OOD_RULE_COMBO,
    RULE_ORDER,
    RULE_SPECS,
    build_llm_messages,
    check_clues_preserved,
    compile_rule_graph,
    decode_rule_mask,
    encode_rule_mask,
    find_rule_conflicts,
    is_valid_solution,
    normalize_rule_ids,
    render_rule_prompt,
    rule_ids_to_key,
    rule_key_to_ids,
)
from solver_generator import (
    DIFFICULTY_ORDER,
    DIFFICULTY_TO_ID,
    apply_rule_preserving_symmetry,
    array_to_grid,
    canonical_solution_hash,
    compute_candidates,
    count_solutions,
    generate_puzzle,
    grid_to_array,
    normalize_grid_str,
    solve_logic_only,
    solve_with_trace,
)

ALL_SIX_FAMILIES = (*DEFAULT_RULE_FAMILIES, OOD_RULE_COMBO)


def test_rule_registry_constants_and_encoding() -> None:
    assert RULE_ORDER == ("classic", "diagonal", "anti_king", "anti_knight", "hyper")
    assert len(EDGE_CHANNEL_NAMES) == 9
    assert len(HYPER_WINDOWS) == 4
    assert set(RULE_SPECS.keys()) == set(RULE_ORDER)

    # Classic is always injected and canonicalized in RULE_ORDER
    assert normalize_rule_ids(["anti_king", "diagonal"]) == ("classic", "diagonal", "anti_king")
    assert rule_ids_to_key(["hyper", "classic"]) == "classic+hyper"
    assert rule_key_to_ids("diagonal+anti_king") == ("classic", "diagonal", "anti_king")

    mask = encode_rule_mask(["diagonal", "hyper"])
    assert mask.dtype == np.uint8
    assert mask.shape == (5,)
    assert mask.tolist() == [1, 1, 0, 0, 1]
    assert decode_rule_mask(mask) == ("classic", "diagonal", "hyper")

    compiled = compile_rule_graph(OOD_RULE_COMBO)
    assert decode_rule_mask(compiled.rule_mask_int) == OOD_RULE_COMBO

    with pytest.raises(ValueError):
        normalize_rule_ids(["classic", "unknown_rule"])
    with pytest.raises(ValueError):
        decode_rule_mask([1, 0, 1])


def test_compiled_rule_graph_tensors_and_peers() -> None:
    classic = compile_rule_graph(("classic",))
    assert classic.edge_tensor.shape == (9, 81, 81)
    assert classic.edge_tensor.dtype == np.uint8
    assert len(classic.houses) == 27
    # Classic Sudoku: every cell has exactly 20 peers -> 81*20/2 = 810 undirected edges
    assert all(len(p) == 20 for p in classic.peers)
    assert classic.active_edge_count == 810
    assert int(classic.edge_tensor[0].sum()) == 81  # self channel

    # Symmetry & bitmask consistency across all 6 rule families
    for fam in ALL_SIX_FAMILIES:
        comp = compile_rule_graph(fam)
        assert np.array_equal(comp.edge_tensor, np.transpose(comp.edge_tensor, (0, 2, 1)))
        for idx in range(81):
            assert idx not in comp.peers[idx]
            reconstructed = sum(1 << p for p in comp.peers[idx])
            assert comp.peer_bitmasks[idx] == reconstructed
        if fam != ("classic",):
            assert comp.active_edge_count > classic.active_edge_count

    diag = compile_rule_graph(("classic", "diagonal"))
    assert len(diag.houses) == 29
    hyper = compile_rule_graph(("classic", "hyper"))
    assert len(hyper.houses) == 31


def test_prompts_and_messages() -> None:
    puzzle = "0" * 81
    prompt = render_rule_prompt(OOD_RULE_COMBO)
    assert "Diagonal" in prompt
    assert "Anti-King" in prompt

    for style in ("standard", "cot", "compact"):
        msgs = build_llm_messages(puzzle, OOD_RULE_COMBO, style=style)
        assert len(msgs) == 2
        assert msgs[0]["role"] == "system"
        assert msgs[1]["role"] == "user"
        assert puzzle in msgs[1]["content"]

    with pytest.raises(ValueError):
        build_llm_messages(puzzle, ("classic",), style="invalid_style")
    with pytest.raises(ValueError):
        build_llm_messages("1234", ("classic",))


def test_rule_conflict_tagging_for_every_rule_type() -> None:
    def grid_with(placements: dict[int, int]) -> str:
        cells = ["0"] * 81
        for idx, digit in placements.items():
            cells[idx] = str(digit)
        return "".join(cells)

    # Classic row + box conflict
    c_classic = find_rule_conflicts(grid_with({0: 5, 1: 5}), ("classic",))
    channels = {c.channel for c in c_classic}
    assert {"same_row", "same_box"}.issubset(channels)
    assert all(c.rule_id == "classic" for c in c_classic)
    assert c_classic[0].to_dict()["digit"] == 5

    # Main diagonal conflict (R1C1=0 and R5C5=40)
    c_diag = find_rule_conflicts(grid_with({0: 7, 40: 7}), ("classic", "diagonal"))
    assert any(c.rule_id == "diagonal" and c.channel == "main_diag" for c in c_diag)

    # Anti-diagonal conflict (R1C9=8 and R9C1=72)
    c_adiag = find_rule_conflicts(grid_with({8: 3, 72: 3}), ("classic", "diagonal"))
    assert any(c.rule_id == "diagonal" and c.channel == "anti_diag" for c in c_adiag)

    # Anti-king conflict across box boundary: R3C3 (idx 20) and R4C4 (idx 30)
    c_king = find_rule_conflicts(grid_with({20: 9, 30: 9}), ("classic", "anti_king"))
    assert any(c.rule_id == "anti_king" and c.channel == "anti_king" for c in c_king)

    # Anti-knight conflict: R1C1 (idx 0) and R2C3 (idx 11)
    c_knight = find_rule_conflicts(grid_with({0: 4, 11: 4}), ("classic", "anti_knight"))
    assert any(c.rule_id == "anti_knight" and c.channel == "anti_knight" for c in c_knight)

    # Hyper window conflict across box boundary: R2C2 (idx 10) and R4C4 (idx 30)
    c_hyper = find_rule_conflicts(grid_with({10: 6, 30: 6}), ("classic", "hyper"))
    assert any(c.rule_id == "hyper" and c.channel == "hyper_window" for c in c_hyper)

    # Clue preservation
    puz = grid_with({0: 5, 10: 8})
    pred_ok = grid_with({0: 5, 10: 8, 20: 1})
    pred_bad = grid_with({0: 9, 10: 8, 20: 1})
    assert check_clues_preserved(puz, pred_ok) == (True, [])
    assert check_clues_preserved(puz, pred_bad) == (False, [0])
    assert check_clues_preserved(puz, "short") == (False, [0, 10])


@pytest.mark.parametrize("rule_ids", ALL_SIX_FAMILIES)
def test_generate_solve_uniqueness_and_symmetries(rule_ids: tuple[str, ...]) -> None:
    rng = random.Random(101 + len(rule_ids) * 17)
    gp = generate_puzzle(rule_ids, rng=rng, target_difficulty="medium", max_attempts=5)

    assert gp.rule_ids == rule_ids
    assert gp.difficulty in DIFFICULTY_ORDER
    assert DIFFICULTY_TO_ID[gp.difficulty] in range(4)
    assert is_valid_solution(gp.solution, rule_ids, gp.puzzle)
    assert count_solutions(gp.puzzle, rule_ids, limit=2) == 1

    trace = solve_with_trace(gp.puzzle, rule_ids, count_limit=2)
    assert trace.solved and trace.is_unique and trace.solution == gp.solution

    # Logic-only solver never introduces conflicts and preserves clues
    logic_ok, logic_grid = solve_logic_only(gp.puzzle, rule_ids)
    assert check_clues_preserved(gp.puzzle, logic_grid)[0]
    assert find_rule_conflicts(logic_grid, rule_ids) == []
    if logic_ok:
        assert logic_grid == gp.solution

    # Candidates for every blank must include the true solution digit
    candidates = compute_candidates(gp.puzzle, rule_ids)
    assert len(candidates) == 81
    for idx, ch in enumerate(gp.puzzle):
        if ch == "0":
            assert int(gp.solution[idx]) in candidates[idx]
        else:
            assert candidates[idx] == []

    # Round-trip grid array helpers
    arr = grid_to_array(gp.puzzle)
    assert arr.shape == (81,) and arr.dtype == np.uint8
    assert array_to_grid(arr) == normalize_grid_str(gp.puzzle)

    # D4 x S9 canonical solution hash invariance + rule-preserving symmetry
    orig_hash = canonical_solution_hash(gp.solution)
    assert orig_hash == gp.solution_canonical_hash
    for _ in range(5):
        sym_puz, sym_sol = apply_rule_preserving_symmetry(gp.puzzle, gp.solution, rule_ids, rng=rng)
        assert is_valid_solution(sym_sol, rule_ids, sym_puz)
        assert canonical_solution_hash(sym_sol) == orig_hash
        assert count_solutions(sym_puz, rule_ids, limit=2) == 1


def test_canonical_hash_explicit_d4_and_s9_invariance() -> None:
    rng = random.Random(7)
    gp = generate_puzzle(("classic",), rng=rng, target_difficulty="easy", max_attempts=3)
    sol = gp.solution
    base_hash = canonical_solution_hash(sol)

    # Rotate 90 degrees CW + flip + random S9 relabeling
    mat = np.array([int(c) for c in sol]).reshape(9, 9)
    digits = list(range(1, 10))
    for k in range(4):
        for flip in (False, True):
            transformed = np.rot90(mat, k)
            if flip:
                transformed = np.fliplr(transformed)
            rng.shuffle(digits)
            perm = {i + 1: digits[i] for i in range(9)}
            relabeled = "".join(str(perm[int(v)]) for v in transformed.reshape(-1))
            assert canonical_solution_hash(relabeled) == base_hash
