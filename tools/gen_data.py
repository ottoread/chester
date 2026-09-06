"""Generate training positions for the evaluation net by engine self-play.

Each worker plays games from the neutral opening set (plus a few random plies for
diversity) using the v2_4 engine at a fixed depth, and records every quiet position
with the engine's own search score. Labels are therefore produced by a network-free
engine we wrote ourselves, which the competition rules allow.

Output: data/positions_<worker>_<chunk>.npz with arrays
    bb     int64[N, 12]   piece bitboards (WP..BK)
    side   int8[N]        side to move (0 white, 1 black)
    score  int16[N]       search score in centipawns from White's point of view
    result int8[N]        game result from White's point of view: 1 win, 0 draw, -1 loss

    python -m tools.gen_data --workers 20 --positions 4000000 --depth 6
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import threading
import time
from multiprocessing import Process, Value
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = ROOT / "versions" / "v2_4"  # overridden by --engine
DATA_DIR = ROOT / "data"  # overridden by --out-dir

MAX_PLIES = 300
CHUNK = 50_000
SCORE_CLIP = 2000


def worker(  # type: ignore[no-untyped-def]
    idx: int, target: int, depth: int, counter, seed: int, engine_dir: Path, data_dir: Path
) -> None:
    sys.path.insert(0, str(engine_dir))
    import chess

    import nbcore
    import nbsearch
    from tools.openings import opening_fens

    rng = random.Random(seed)
    fens = [*opening_fens(), chess.STARTING_FEN]
    arrays = nbcore.new_arrays()
    pos, mb, moves = arrays[0], arrays[1], arrays[2]
    acc = arrays[3] if len(arrays) > 3 else None  # NNUE builds carry accumulators
    arr = nbsearch.new_search_arrays()
    acc_args = (acc,) if acc is not None else ()

    def search(depth: int) -> tuple[int, int]:
        n_root = nbsearch.legal_root_moves(pos, mb, *acc_args, moves, arr["root_moves"])
        if n_root == 0:
            return 0, 0
        arr["ctrl"][:] = 0
        best, score = int(arr["root_moves"][0]), 0
        for d in range(1, depth + 1):
            score = int(
                nbsearch.search_root(
                    pos,
                    mb,
                    *acc_args,
                    moves,
                    arr["scores"],
                    arr["tt_key"],
                    arr["tt_data"],
                    arr["heur"],
                    arr["stack"],
                    arr["hist_keys"],
                    0,
                    arr["ctrl"],
                    arr["cont"],
                    arr["root_moves"],
                    n_root,
                    d,
                    -nbsearch.INF,
                    nbsearch.INF,
                )
            )
            best = int(arr["ctrl"][nbsearch.C_ROOT_BEST])
            rm = arr["root_moves"]
            k = int(np.where(rm[:n_root] == best)[0][0])
            if k:
                rm[1 : k + 1] = rm[0:k].copy()
                rm[0] = best
        return best, score

    bb_buf = np.zeros((CHUNK, 12), dtype=np.int64)
    side_buf = np.zeros(CHUNK, dtype=np.int8)
    score_buf = np.zeros(CHUNK, dtype=np.int16)
    result_buf = np.zeros(CHUNK, dtype=np.int8)
    n = 0
    chunk_id = 0
    produced = 0

    def flush() -> None:
        nonlocal n, chunk_id
        if n == 0:
            return
        np.savez_compressed(
            data_dir / f"positions_{idx}_{chunk_id}.npz",
            bb=bb_buf[:n],
            side=side_buf[:n],
            score=score_buf[:n],
            result=result_buf[:n],
        )
        chunk_id += 1
        n = 0

    while produced < target:
        board = chess.Board(rng.choice(fens))
        for _ in range(rng.randint(0, 6)):
            legal = list(board.legal_moves)
            if not legal:
                break
            board.push(rng.choice(legal))
        if board.is_game_over():
            continue
        arr["tt_key"][:] = 0
        arr["tt_data"][:] = 0
        arr["heur"][:] = 0
        arr["cont"][:] = 0
        game_start = n
        game_positions = 0
        result = 0
        while True:
            if board.is_game_over(claim_draw=True) or len(board.move_stack) >= MAX_PLIES:
                outcome = board.outcome(claim_draw=True)
                if outcome is not None and outcome.winner is not None:
                    result = 1 if outcome.winner == chess.WHITE else -1
                break
            nbcore.set_fen(pos, mb, board.fen())
            if acc is not None:
                nbcore.acc_refresh(pos, mb, acc, 0)
            best, score = search(depth)
            if best == 0:
                break
            move = chess.Move.from_uci(nbcore.move_to_uci(best))
            quiet = not board.is_capture(move) and move.promotion is None and not board.is_check()
            if quiet and abs(score) < nbsearch.MATE_BOUND:
                white_score = score if board.turn == chess.WHITE else -score
                bb_buf[n] = pos[0, 0:12]
                side_buf[n] = 0 if board.turn == chess.WHITE else 1
                score_buf[n] = max(-SCORE_CLIP, min(SCORE_CLIP, white_score))
                result_buf[n] = 0
                n += 1
                game_positions += 1
                if n == CHUNK:
                    # Result for this game is not known yet; flush what we have with 0.
                    flush()
                    game_start = 0
            # Occasional random move early on for diversity.
            if len(board.move_stack) < 16 and rng.random() < 0.08:
                move = rng.choice(list(board.legal_moves))
            board.push(move)
        if n > game_start:
            result_buf[game_start:n] = result
        produced += game_positions
        with counter.get_lock():
            counter.value += game_positions
    flush()


def main() -> None:
    parser = argparse.ArgumentParser(description="Self-play data generation for the eval net.")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    parser.add_argument("--positions", type=int, default=2_000_000)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--engine", type=Path, default=ENGINE_DIR)
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(exist_ok=True)
    per_worker = args.positions // args.workers + 1
    counter = Value("q", 0)
    procs = [
        Process(
            target=worker,
            args=(i, per_worker, args.depth, counter, args.seed * 1000 + i, args.engine, args.out_dir),
        )
        for i in range(args.workers)
    ]
    started = time.monotonic()
    for p in procs:
        p.start()

    def report() -> None:
        while any(p.is_alive() for p in procs):
            time.sleep(30)
            done = counter.value
            rate = done / max(1e-9, time.monotonic() - started)
            print(f"{done:,} positions, {rate:,.0f}/s", flush=True)

    threading.Thread(target=report, daemon=True).start()
    for p in procs:
        p.join()
    print(f"done: {counter.value:,} positions in {time.monotonic() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
