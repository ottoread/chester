"""Independent engine correctness checks and diagnostic position benchmarks.

Each invocation imports one engine in a fresh process. Reference moves come from
the user's annotated games; they are diagnostics, not unique-solution assertions.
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


def reset(a: Any, fen: str) -> None:
    for array in (a.TT_KEY, a.TT_DATA, a.HEUR, a.CONT, a.STACK, a.CTRL):
        array[:] = 0
    a.n_hist = 0
    a.core.set_fen(a.POS, a.MB, fen, a.ACC)
    a.CTRL[a.search.C_US] = a.POS[0, a.core.P_SIDE]


def state(a: Any) -> tuple[Any, ...]:
    return (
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
    )


def check(a: Any) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, fen, depth, expected in [
        ("start_perft", chess.STARTING_FEN, 4, 197281),
        (
            "kiwipete_perft",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            3,
            97862,
        ),
        ("ep_perft", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 4, 43238),
    ]:
        reset(a, fen)
        actual = int(a.core.perft(a.POS, a.MB, a.MOVES, 0, depth))
        assert actual == expected, (name, actual)
        result[name] = actual
    rng = random.Random(4321)
    special = [
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
        "4k2r/6P1/8/8/8/8/1p6/R3K3 w - - 0 1",
    ]
    board = chess.Board()
    other_pos, other_mb, _ = a.core.new_arrays()
    other_acc = np.zeros_like(a.ACC)
    digest = hashlib.sha256()
    children = 0
    for sample in range(203):
        if sample < 3:
            board = chess.Board(special[sample])
        elif sample == 3 or board.is_game_over():
            board = chess.Board()
        a.core.set_fen(a.POS, a.MB, board.fen(), a.ACC)
        n = int(a.search.legal_root_moves(a.POS, a.MB, a.MOVES, a.ROOT_MOVES, a.ACC))
        legal = {a.core.move_to_uci(int(m)) for m in a.ROOT_MOVES[:n]}
        assert legal == {m.uci() for m in board.legal_moves}, board.fen()
        for move in list(board.legal_moves):
            encoded = a.core.encode_uci(a.POS, a.MB, move.uci())
            assert a.core.is_pseudo_legal(a.POS, a.MB, 0, encoded)
            assert bool(a.core.gives_check(a.POS, a.MB, 0, encoded)) == board.gives_check(move)
            assert a.core.make_move(a.POS, a.MB, 0, encoded, a.ACC)
            board.push(move)
            a.core.set_fen(other_pos, other_mb, board.fen(), other_acc)
            board.pop()
            score = int(a.search.evaluate(a.POS, a.MB, 1, a.ACC))
            assert score == int(a.search.evaluate(other_pos, other_mb, 0, other_acc))
            np.testing.assert_array_equal(a.ACC[1], other_acc[0])
            assert a.POS[1, a.core.P_KEY] == other_pos[0, a.core.P_KEY]
            digest.update(score.to_bytes(8, "little", signed=True))
            children += 1
        if not board.is_game_over():
            board.push(rng.choice(list(board.legal_moves)))
    result.update(legal_children_and_accumulators=children, evaluation_sha256=digest.hexdigest())

    delayed = 0
    for game in range(12):
        board = chess.Board(special[game] if game < 3 else chess.STARTING_FEN)
        a.core.set_fen(a.POS, a.MB, board.fen(), a.ACC)
        for ply in range(32):
            if board.is_game_over():
                break
            if ply % 7 == 3 and not board.is_check():
                a.core.make_null(a.POS, a.MB, ply, a.ACC)
                board.push(chess.Move.null())
            else:
                move = rng.choice(list(board.legal_moves))
                a.core.set_fen(other_pos, other_mb, board.fen(), other_acc)
                encoded = a.core.encode_uci(other_pos, other_mb, move.uci())
                assert a.core.make_move(a.POS, a.MB, ply, encoded, a.ACC)
                board.push(move)
            if ply % 4 == 3:
                a.core.set_fen(other_pos, other_mb, board.fen(), other_acc)
                assert int(a.search.evaluate(a.POS, a.MB, ply + 1, a.ACC)) == int(
                    a.search.evaluate(other_pos, other_mb, 0, other_acc)
                )
                np.testing.assert_array_equal(a.ACC[ply + 1], other_acc[0])
                delayed += 1
    result["delayed_and_null_accumulators"] = delayed
    for name, fen, expected in [
        ("stalemate", "7k/5K2/6Q1/8/8/8/8/8 b - - 0 1", 0),
        ("dead_bishop", "7k/8/8/8/8/8/8/KB6 w - - 0 1", 0),
        ("mate_at_fifty", "7k/6Q1/5K2/8/8/8/8/8 b - - 100 1", -a.search.MATE),
    ]:
        reset(a, fen)
        actual = int(a.search.qsearch(*state(a), 0, -a.search.INF, a.search.INF))
        result[name] = {"actual": actual, "expected": expected, "pass": actual == expected}
    reset(a, chess.STARTING_FEN)
    n = int(a.search.legal_root_moves(a.POS, a.MB, a.MOVES, a.ROOT_MOVES, a.ACC))
    a.run_root(2, 1500, 1600, n)
    data = int(a.TT_DATA[int(a.POS[0, a.core.P_KEY]) & a.search.TT_MASK])
    flag = (data >> 58) & 3
    result["root_fail_low"] = {"actual": flag, "expected": 2, "pass": flag == 2}
    reset(a, chess.STARTING_FEN)
    raw = int(a.search.evaluate(a.POS, a.MB, 0, a.ACC))
    key = int(a.POS[0, a.core.P_KEY])
    a.search.tt_store(a.TT_KEY, a.TT_DATA, key, 0, raw + 100, raw, 0, a.search.FLAG_LOWER)
    a.search.negamax(*state(a), 0, 2, -a.search.INF, a.search.INF, True, False, 0)
    cached = ((int(a.TT_DATA[key & a.search.TT_MASK]) >> 34) & 0xFFFF) - 32768
    result["raw_static_eval"] = {"actual": cached, "expected": raw, "pass": cached == raw}
    reset(a, "7k/8/8/8/8/8/8/KR6 w - - 99 1")
    a.core.make_null(a.POS, a.MB, 0, a.ACC)
    halfmove = int(a.POS[1, a.core.P_HALFMOVE])
    result["null_move_draw_clock"] = {"actual": halfmove, "expected": 0, "pass": halfmove == 0}
    reset(a, "8/k1P5/2K5/8/8/8/8/8 w - - 0 1")
    a.search.qsearch(*state(a), 0, -a.search.INF, a.search.INF)
    # Stand-pat may exceed every promotion's neural score. Verify that all four
    # legal promotion continuations were considered rather than asserting a PV.
    nodes = int(a.CTRL[a.search.C_NODES])
    result["underpromotion_branches"] = {"nodes": nodes, "minimum": 5, "pass": nodes >= 5}
    if a.TABLEBASE is not None:
        reset(a, "8/k1P5/2K5/8/8/8/8/8 w - - 0 1")
        board = chess.Board("8/k1P5/2K5/8/8/8/8/8 w - - 0 1")
        move = a.tablebase_move(board)
        assert move in board.legal_moves
        board.push(move)
        assert a.TABLEBASE.probe_wdl(board) == -2
        result["tablebase_preserves_win"] = True
    return result


def benchmark(a: Any, seconds: float) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = json.loads((ROOT / "docs/v4_review/positions.json").read_text())
    for row in rows:
        reset(a, row["fen"])
        timer = threading.Timer(seconds, a.stop_search)
        timer.start()
        started = time.perf_counter()
        try:
            selected = a.iterative_deepening(1e9, False)
        finally:
            timer.cancel()
            timer.join()
        elapsed = time.perf_counter() - started
        row.update(
            selected=a.core.move_to_uci(selected),
            score=int(a.CTRL[a.search.C_ROOT_SCORE]),
            nodes=int(a.CTRL[a.search.C_NODES]),
            seconds=elapsed,
        )
        print(json.dumps(row), flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--mode", choices=["check", "bench"], default="check")
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-pass", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(args.engine.resolve()))
    started = time.perf_counter()
    a = importlib.import_module("agent")
    init_seconds = time.perf_counter() - started
    assert a.ENGINE_OK, "The compiled engine must initialize; fallback is not a passing test"
    result = check(a) if args.mode == "check" else benchmark(a, args.seconds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {"engine": str(args.engine), "init_seconds": init_seconds, "result": result}, indent=2
        )
        + "\n"
    )
    if args.mode == "check":
        print(json.dumps(result, indent=2), flush=True)
        if args.require_pass:
            assert isinstance(result, dict)
            assert all(v.get("pass", True) for v in result.values() if isinstance(v, dict))


if __name__ == "__main__":
    main()
