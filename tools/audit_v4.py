"""Reproducible correctness and search probes for archived engine versions.

Run each engine in its own process: its modules and JIT globals are not interchangeable.
The positions are from the user's games, not a training or runtime lookup database.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import random
import sys
import threading
import time
from pathlib import Path
from typing import Any

import chess
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def cases() -> list[dict[str, Any]]:
    data = json.loads((ROOT / "docs/jbg_review_positions.json").read_text())
    result = []
    for game in data["games"]:
        board = chess.Board(game["fen"])
        history = []
        for san in game["moves"].split():
            history.append(board.fen())
            for case in game["positions"]:
                if board.fullmove_number == case["move"] and board.turn == (case["side"] == "w"):
                    assert board.parse_san(san).uci() == case["played"]
                    assert chess.Move.from_uci(case["reference"]) in board.legal_moves
                    result.append(
                        {
                            **case,
                            "round": game["round"],
                            "fen": board.fen(),
                            "history": history.copy(),
                        }
                    )
            board.push_san(san)
    return result


def reset(a: Any, fen: str, history: list[str] | None = None) -> None:
    a.TT_KEY[:] = 0
    a.TT_DATA[:] = 0
    a.HEUR[:] = 0
    a.CONT[:] = 0
    a.STACK[:] = 0
    a.CTRL[:] = 0
    a.n_hist = 0
    for old_fen in history or []:
        a.core.set_fen(a.POS, a.MB, old_fen, a.ACC)
        a.HIST_KEYS[a.n_hist] = a.POS[0, a.core.P_KEY]
        a.n_hist += 1
    a.core.set_fen(a.POS, a.MB, fen, a.ACC)
    a.CTRL[a.search.C_US] = a.POS[0, a.core.P_SIDE]


def qscore(a: Any) -> int:
    return int(
        a.search.qsearch(
            a.POS,
            a.MB,
            a.MOVES,
            a.SCORES,
            a.TT_KEY,
            a.TT_DATA,
            a.HEUR,
            a.STACK,
            a.HIST_KEYS,
            a.n_hist,
            a.CTRL,
            a.CONT,
            a.ACC,
            0,
            -a.search.INF,
            a.search.INF,
        )
    )


def correctness(a: Any) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    for name, fen, depth, expected in [
        ("start", chess.STARTING_FEN, 4, 197281),
        (
            "kiwipete",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            3,
            97862,
        ),
        ("en_passant", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 4, 43238),
    ]:
        reset(a, fen)
        actual = int(a.core.perft(a.POS, a.MB, a.MOVES, 0, depth))
        assert actual == expected, (name, actual, expected)
        checks[name] = actual

    rng = random.Random(4321)
    board = chess.Board()
    child_pos, child_mb, _ = a.core.new_arrays()
    child_acc = np.zeros_like(a.ACC)
    count = 0
    evaluations = hashlib.sha256()
    special = [
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
        "4k2r/6P1/8/8/8/8/1p6/R3K3 w - - 0 1",
    ]
    for sample in range(203):
        if sample < len(special):
            board = chess.Board(special[sample])
        elif sample == len(special) or board.is_game_over():
            board = chess.Board()
        a.core.set_fen(a.POS, a.MB, board.fen(), a.ACC)
        n = int(a.search.legal_root_moves(a.POS, a.MB, a.MOVES, a.ROOT_MOVES, a.ACC))
        legal_uci = {a.core.move_to_uci(int(m)) for m in a.ROOT_MOVES[:n]}
        assert legal_uci == {m.uci() for m in board.legal_moves}, board.fen()
        for move in list(board.legal_moves):
            encoded = a.core.encode_uci(a.POS, a.MB, move.uci())
            assert a.core.is_pseudo_legal(a.POS, a.MB, 0, encoded)
            assert bool(a.core.gives_check(a.POS, a.MB, 0, encoded)) == board.gives_check(move)
            assert a.core.make_move(a.POS, a.MB, 0, encoded, a.ACC)
            board.push(move)
            a.core.set_fen(child_pos, child_mb, board.fen(), child_acc)
            board.pop()
            assert int(a.POS[1, a.core.P_KEY]) == int(child_pos[0, a.core.P_KEY])
            score = int(a.search.evaluate(a.POS, a.MB, 1, a.ACC))
            assert score == int(a.search.evaluate(child_pos, child_mb, 0, child_acc))
            np.testing.assert_array_equal(a.ACC[1], child_acc[0])
            evaluations.update(score.to_bytes(8, "little", signed=True))
            count += 1
        if not board.is_game_over():
            board.push(rng.choice(list(board.legal_moves)))
    checks["legal_children_and_accumulators"] = count
    checks["evaluation_sha256"] = evaluations.hexdigest()

    # Delay evaluation across multiple real and null moves, then revisit siblings.
    delayed = 0
    for game_idx in range(12):
        board = chess.Board(
            special[game_idx % len(special)] if game_idx < 3 else chess.STARTING_FEN
        )
        a.core.set_fen(a.POS, a.MB, board.fen(), a.ACC)
        for ply in range(32):
            if board.is_game_over():
                break
            if ply % 7 == 3 and not board.is_check():
                a.core.make_null(a.POS, a.MB, ply, a.ACC)
                board.push(chess.Move.null())
            else:
                move = rng.choice(list(board.legal_moves))
                # encode_uci works on row zero; use a fresh board for encoding.
                a.core.set_fen(child_pos, child_mb, board.fen(), child_acc)
                encoded = a.core.encode_uci(child_pos, child_mb, move.uci())
                assert a.core.make_move(a.POS, a.MB, ply, encoded, a.ACC)
                board.push(move)
            if ply % 4 == 3:
                a.core.set_fen(child_pos, child_mb, board.fen(), child_acc)
                assert int(a.search.evaluate(a.POS, a.MB, ply + 1, a.ACC)) == int(
                    a.search.evaluate(child_pos, child_mb, 0, child_acc)
                )
                np.testing.assert_array_equal(a.ACC[ply + 1], child_acc[0])
                delayed += 1
    checks["delayed_and_null_accumulators"] = delayed

    for name, fen, expected in [
        ("stalemate", "7k/5K2/6Q1/8/8/8/8/8 b - - 0 1", 0),
        ("dead_bishop", "7k/8/8/8/8/8/8/KB6 w - - 0 1", 0),
        ("mate_at_fifty", "7k/6Q1/5K2/8/8/8/8/8 b - - 100 1", -a.search.MATE),
    ]:
        reset(a, fen)
        actual = qscore(a)
        checks[name] = {"actual": actual, "expected": expected, "pass": actual == expected}

    reset(a, chess.STARTING_FEN)
    n = int(a.search.legal_root_moves(a.POS, a.MB, a.MOVES, a.ROOT_MOVES, a.ACC))
    a.run_root(2, 1500, 1600, n)
    flag = (int(a.TT_DATA[int(a.POS[0, a.core.P_KEY]) & a.search.TT_MASK]) >> 58) & 3
    checks["root_fail_low"] = {
        "actual": flag,
        "expected": a.search.FLAG_UPPER,
        "pass": flag == a.search.FLAG_UPPER,
    }

    # An injected bound must not become the cached static NNUE evaluation.
    reset(a, chess.STARTING_FEN)
    raw_eval = int(a.search.evaluate(a.POS, a.MB, 0, a.ACC))
    key = int(a.POS[0, a.core.P_KEY])
    a.search.tt_store(a.TT_KEY, a.TT_DATA, key, 0, raw_eval + 100, raw_eval, 0, a.search.FLAG_LOWER)
    a.search.negamax(
        a.POS,
        a.MB,
        a.MOVES,
        a.SCORES,
        a.TT_KEY,
        a.TT_DATA,
        a.HEUR,
        a.STACK,
        a.HIST_KEYS,
        0,
        a.CTRL,
        a.CONT,
        a.ACC,
        0,
        2,
        -a.search.INF,
        a.search.INF,
        True,
        False,
        0,
    )
    cached_eval = ((int(a.TT_DATA[key & a.search.TT_MASK]) >> 34) & 0xFFFF) - 32768
    checks["raw_static_eval"] = {
        "actual": cached_eval,
        "expected": raw_eval,
        "pass": cached_eval == raw_eval,
    }

    reset(a, "7k/8/8/8/8/8/8/KR6 w - - 99 1")
    a.core.make_null(a.POS, a.MB, 0, a.ACC)
    halfmove = int(a.POS[1, a.core.P_HALFMOVE])
    checks["null_move_draw_clock"] = {"actual": halfmove, "expected": 0, "pass": halfmove == 0}
    return checks


def benchmark(a: Any, seconds: float, depth: int, case_filter: str) -> list[dict[str, Any]]:
    rows = []
    for case in cases():
        if case_filter and f"{case['round']}:{case['move']}" not in case_filter.split(","):
            continue
        reset(a, case["fen"], case["history"])
        started = time.perf_counter()
        if depth:
            n = int(a.search.legal_root_moves(a.POS, a.MB, a.MOVES, a.ROOT_MOVES, a.ACC))
            for d in range(1, depth + 1):
                a.run_root(d, -a.search.INF, a.search.INF, n)
                a.promote(int(a.CTRL[a.search.C_ROOT_BEST]), n)
            move = int(a.CTRL[a.search.C_ROOT_BEST])
        else:
            timer = threading.Timer(seconds, a.stop_search)
            timer.start()
            try:
                move = a.iterative_deepening(1e9, False)
            finally:
                timer.cancel()
                timer.join()
        elapsed = time.perf_counter() - started
        uci = a.core.move_to_uci(move)
        assert chess.Move.from_uci(uci) in chess.Board(case["fen"]).legal_moves
        row = {k: v for k, v in case.items() if k != "history"}
        row.update(
            selected=uci,
            score=int(a.CTRL[a.search.C_ROOT_SCORE]),
            nodes=int(a.CTRL[a.search.C_NODES]),
            seconds=round(elapsed, 4),
            nps=round(int(a.CTRL[a.search.C_NODES]) / elapsed),
        )
        print(json.dumps(row), flush=True)
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--mode", choices=["check", "bench"], default="check")
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--depth", type=int, default=0)
    parser.add_argument(
        "--cases", default="", help="Optional round:move pairs, separated by commas"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.engine.resolve()))
    started = time.perf_counter()
    a = importlib.import_module("agent")
    init_s = time.perf_counter() - started
    assert a.ENGINE_OK, "Tests must use the compiled engine, not the fallback"
    print(f"Engine initialized in {init_s:.2f}s", flush=True)
    result = (
        correctness(a)
        if args.mode == "check"
        else benchmark(a, args.seconds, args.depth, args.cases)
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"engine": str(args.engine), "init_seconds": init_s, "result": result}, indent=2)
        + "\n"
    )
    if args.mode == "check":
        print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
