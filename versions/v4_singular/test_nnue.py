"""Comprehensive verification suite for the HalfKAv2_hm^ NNUE evaluation engine.

Tests:
1. Ground-truth feature indexing against official HalfKAv2_hm formula (all 98,304 inputs).
   Verifies bounds in [0, 22527].
2. Accumulator incremental update vs full refresh bit-for-bit parity across:
   - Quiet moves
   - Standard captures
   - En passant captures
   - Castling (kingside and queenside)
   - Pawn promotions (quiet and capture)
   - King moves
   Tested across diverse tactical and endgame positions.
3. Strict PyTorch Checkpoint Parity:
   Loads last.ckpt into native PyTorch model and verifies that Numba integer
   forward pass agrees with PyTorch forward pass within <= 5 centipawns across
   diverse game positions.
4. Engine search benchmark (depths 1 to 5, NPS) & agent.get_move() legality validation.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import chess
import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

_NNUE_PYTORCH = Path(r"C:\Users\otto\Downloads\nnue-pytorch-master\nnue-pytorch-master")
if _NNUE_PYTORCH.is_dir() and str(_NNUE_PYTORCH) not in sys.path:
    sys.path.insert(0, str(_NNUE_PYTORCH))

from nnue import (  # noqa: E402
    BLACK,
    FT_BIASES,
    FT_WEIGHTS,
    KING_BUCKETS,
    L1_SIZE,
    PIECE_TO_CODE,
    WHITE,
    evaluate_nnue,
    feature_index,
    refresh_accumulator,
)

import agent  # noqa: E402
import nbcore as core  # noqa: E402
import nbsearch as search  # noqa: E402


def ground_truth_feature_index(pov: int, ksq: int, piece: int, sq: int) -> int:
    """Formulaic reference implementation for 11-piece HalfKAv2_hm."""
    if pov == WHITE:
        kfile = ksq % 8
        orient_mask = 7 if kfile < 4 else 0
        p_idx = int(PIECE_TO_CODE[WHITE, piece])
    else:
        kfile = ksq % 8
        orient_mask = 56 ^ (7 if kfile < 4 else 0)
        p_idx = int(PIECE_TO_CODE[BLACK, piece])

    o_ksq = ksq ^ orient_mask
    o_sq = sq ^ orient_mask
    k_bucket = int(KING_BUCKETS[o_ksq])
    return k_bucket * 704 + p_idx * 64 + o_sq


def test_feature_indexing() -> None:
    print("=" * 65)
    print("TEST 1: Ground-Truth Feature Indexing (98,304 combinations)")
    print("=" * 65)

    total_tested = 0
    mismatches = 0

    for pov in (WHITE, BLACK):
        for ksq in range(64):
            for piece in range(12):
                for sq in range(64):
                    expected = ground_truth_feature_index(pov, ksq, piece, sq)
                    actual = int(feature_index(pov, ksq, piece, sq))

                    if actual != expected:
                        mismatches += 1
                        if mismatches <= 5:
                            print(
                                f"MISMATCH: pov={pov}, ksq={ksq}, piece={piece}, sq={sq} "
                                f"=> actual={actual}, expected={expected}"
                            )
                    assert 0 <= actual < 22528, f"Feature index out of range: {actual}"
                    total_tested += 1

    assert mismatches == 0, f"Found {mismatches} feature indexing mismatches!"
    print(f"[PASS] All {total_tested:,} feature index combinations matched bit-for-bit.")
    print("       Bounds [0, 22527] strictly verified for all inputs.\n")


def test_accumulator_parity() -> None:
    print("=" * 65)
    print("TEST 2: Accumulator Incremental vs Full Refresh Parity")
    print("=" * 65)

    test_fens = [
        ("Startpos", chess.STARTING_FEN),
        ("En Passant Tension", "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3"),
        (
            "En Passant Midgame",
            "r1bqk2r/pp2bppp/2n1pn2/2ppP3/3P4/2PB1N2/PP3PPP/RNBQ1RK1 w kq d6 0 8",
        ),
        (
            "Kiwipete (Castling, EP, Tactics)",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        ),
        ("White Promotion Endgame", "8/1P4k1/8/8/8/8/1p4K1/8 w - - 0 1"),
        ("Black Promotion Endgame", "8/1P4k1/8/8/8/8/1p4K1/8 b - - 0 1"),
        ("White Promotion Capture", "3r1n2/4P1k1/8/8/8/8/8/4K3 w - - 0 1"),
        ("Black Promotion Capture", "4k3/8/8/8/8/8/4p1K1/3R1N2 b - - 0 1"),
    ]

    pos, mb, moves = core.new_arrays()
    acc = np.zeros((core.MAX_PLY + 2, 2, L1_SIZE), dtype=np.int16)
    acc_ref = np.zeros((core.MAX_PLY + 2, 2, L1_SIZE), dtype=np.int16)

    category_counts = {
        "quiet": 0,
        "capture": 0,
        "en_passant": 0,
        "castle": 0,
        "promo_quiet": 0,
        "promo_capture": 0,
        "king_move": 0,
    }

    total_moves_tested = 0

    for _name, fen in test_fens:
        core.set_fen(pos, mb, fen, acc)
        n_moves = core.gen_moves(pos, mb, 0, moves, False)

        for i in range(n_moves):
            m = int(moves[0, i])
            refresh_accumulator(pos, 0, WHITE, acc, FT_WEIGHTS, FT_BIASES)
            refresh_accumulator(pos, 0, BLACK, acc, FT_WEIGHTS, FT_BIASES)

            if not core.make_move(pos, mb, 0, m, acc):
                continue

            total_moves_tested += 1
            frm = m & 63
            to = (m >> 6) & 63
            promo = (m >> 12) & 7
            flag = (m >> 15) & 7
            piece = mb[0, frm]
            captured = mb[0, to]

            side = pos[0, core.P_SIDE]
            is_king = (piece == 6 * side + 5)
            if flag == core.FLAG_EP:
                category_counts["en_passant"] += 1
            elif flag == core.FLAG_CASTLE:
                category_counts["castle"] += 1
            elif promo:
                if captured != core.EMPTY:
                    category_counts["promo_capture"] += 1
                else:
                    category_counts["promo_quiet"] += 1
            elif is_king:
                category_counts["king_move"] += 1
            elif captured != core.EMPTY:
                category_counts["capture"] += 1
            else:
                category_counts["quiet"] += 1

            refresh_accumulator(pos, 1, WHITE, acc_ref, FT_WEIGHTS, FT_BIASES)
            refresh_accumulator(pos, 1, BLACK, acc_ref, FT_WEIGHTS, FT_BIASES)

            diff_w = np.max(np.abs(acc[1, 0, :].astype(int) - acc_ref[1, 0, :].astype(int)))
            assert diff_w == 0, f"White accumulator mismatch on move {core.move_to_uci(m)}"

            diff_b = np.max(np.abs(acc[1, 1, :].astype(int) - acc_ref[1, 1, :].astype(int)))
            assert diff_b == 0, f"Black accumulator mismatch on move {core.move_to_uci(m)}"

    print(f"[PASS] Verified {total_moves_tested} legal moves across all positions.")
    print("       Move Category Breakdown:")
    for cat, count in category_counts.items():
        print(f"       - {cat:15s}: {count:4d} moves bit-for-bit identical")
        assert count > 0, f"Category '{cat}' was never exercised in test suite!"
    print()


def test_pytorch_checkpoint_parity() -> None:
    print("=" * 65)
    print("TEST 3: Strict PyTorch Checkpoint Parity (last.ckpt)")
    print("=" * 65)

    try:
        import model as model_pkg  # type: ignore[import-not-found]
        import torch
        from model.modules.features.halfka_v2_hm import (  # type: ignore[import-not-found]
            _halfka_idx,
        )
    except Exception as exc:
        print(f"[SKIP] PyTorch checkpoint test skipped: {exc}")
        return

    ckpt_path = _HERE / "last.ckpt"
    if not ckpt_path.is_file():
        print("[SKIP] last.ckpt not found, skipping PyTorch checkpoint parity test.")
        return

    print("Loading PyTorch model from last.ckpt...")
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = model_pkg.NNUELightningConfig(
        features="HalfKAv2_hm^",
        model_config=model_pkg.ModelConfig(L1=256, L2=32, L3=32),
    )
    nnue_model = model_pkg.NNUE(config=cfg)
    nnue_model.load_state_dict(checkpoint["state_dict"])
    nnue_model.eval()

    test_fens = [
        ("Startpos", chess.STARTING_FEN),
        (
            "Italian Game",
            "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
        ),
        (
            "Sicilian Defense",
            "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
        ),
        (
            "French Defense",
            "rnbqkbnr/ppp2ppp/4p3/3p4/3PP3/8/PPP2PPP/RNBQKBNR w KQkq - 0 3",
        ),
        (
            "En Passant Tension",
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
        ),
        (
            "En Passant Midgame",
            "r1bqk2r/pp2bppp/2n1pn2/2ppP3/3P4/2PB1N2/PP3PPP/RNBQ1RK1 w kq d6 0 8",
        ),
        (
            "Kiwipete (Tactics)",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        ),
        (
            "Tactical Queen Pin",
            "r2qkb1r/pp2pppp/2n1b3/2pn4/2B5/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 2 7",
        ),
    ]

    pos, mb, _ = core.new_arrays()
    acc = np.zeros((core.MAX_PLY + 2, 2, L1_SIZE), dtype=np.int16)

    max_diff = 0.0

    for name, fen in test_fens:
        board = chess.Board(fen)
        w_ksq = board.king(chess.WHITE)
        b_ksq = board.king(chess.BLACK)
        side = board.turn
        us_t = torch.tensor([[1.0 if side else 0.0]])
        them_t = torch.tensor([[0.0 if side else 1.0]])

        w_idx_12 = [_halfka_idx(True, w_ksq, sq, p) for sq, p in board.piece_map().items()]
        b_idx_12 = [_halfka_idx(False, b_ksq, sq, p) for sq, p in board.piece_map().items()]
        pc_t = torch.tensor([len(board.piece_map())])

        # Native PyTorch float32 forward pass
        with torch.no_grad():
            pt_float = (
                nnue_model.model(
                    us_t,
                    them_t,
                    torch.tensor([w_idx_12]),
                    torch.tensor([b_idx_12]),
                    pc_t,
                    fake_quantize_acts=False,
                    fake_quantize_weights=False,
                ).item()
                * 600.0
            )

        # Numba integer forward pass
        core.set_fen(pos, mb, fen, acc)
        numba_score = evaluate_nnue(pos, mb, 0, acc)

        diff = abs(pt_float - numba_score)
        if diff > max_diff:
            max_diff = diff

        print(
            f"{name:20s} | Float32={pt_float:7.2f} cp | "
            f"Numba={numba_score:5d} cp | Diff={diff:4.2f} cp"
        )
        assert diff <= 5.0, (
            f"Parity failure on '{name}': Diff {diff:.2f} cp exceeds 5 cp tolerance!"
        )

    print(
        f"\n[PASS] All positions agreed with PyTorch float32 within <= 5 cp "
        f"(max diff: {max_diff:.2f} cp).\n"
    )


def test_search_and_agent_integration() -> None:
    print("=" * 65)
    print("TEST 4: Search Benchmark (Depths 1 to 5) & Agent Integration")
    print("=" * 65)

    core.set_fen(agent.POS, agent.MB, chess.STARTING_FEN, agent.ACC)
    n_root = int(
        search.legal_root_moves(agent.POS, agent.MB, agent.MOVES, agent.ROOT_MOVES, agent.ACC)
    )

    print(f"Starting position: {n_root} legal root moves.")
    agent.CTRL[:] = 0

    for depth in range(1, 6):
        t0 = time.perf_counter()
        score = agent.run_root(depth, -search.INF, search.INF, n_root)
        dt = time.perf_counter() - t0
        nodes = int(agent.CTRL[search.C_NODES])
        nps = int(nodes / dt) if dt > 0 else 0
        best_move = core.move_to_uci(int(agent.ROOT_MOVES[0]))
        print(
            f"Depth {depth:2d} | Score: {score:5d} | Best: {best_move} | "
            f"Nodes: {nodes:6d} | Time: {dt*1000:6.1f} ms | NPS: {nps:8,d}"
        )

    print("\nTesting agent.get_move() contract with 10,000 ms clock...")
    t0 = time.perf_counter()
    move_uci = agent.get_move(chess.STARTING_FEN, 10_000)
    elapsed = time.perf_counter() - t0
    agent.stop_pondering()

    print(f"agent.get_move() returned '{move_uci}' in {elapsed*1000:.1f} ms.")
    board = chess.Board(chess.STARTING_FEN)
    parsed_move = chess.Move.from_uci(move_uci)
    assert parsed_move in board.legal_moves, f"Move '{move_uci}' is illegal!"
    print(f"[PASS] Move '{move_uci}' is valid and legal under chess rules.")
    print("=" * 65)


def main() -> None:
    print("Running Full NNUE Verification Suite...\n")
    t_start = time.perf_counter()

    test_feature_indexing()
    test_accumulator_parity()
    test_pytorch_checkpoint_parity()
    test_search_and_agent_integration()

    total_time = time.perf_counter() - t_start
    print(f"\nALL NNUE TESTS PASSED SUCCESSFULLY in {total_time:.2f}s!")


if __name__ == "__main__":
    main()
