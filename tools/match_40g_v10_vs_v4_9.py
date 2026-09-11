"""40-game match test between v10 and v4_9 at 120s + 0.5s in parallel."""

from __future__ import annotations

import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(r"C:\Users\otto\Documents\GitHub\chester")
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from harness.referee import FAILED_TERMINATIONS, play_match  # noqa: E402
from harness.rules import PLY_CAP  # noqa: E402
from harness.sandbox import local  # noqa: E402
from tools.openings import opening_fens  # noqa: E402


def play_one_game(
    game_idx: int,
    opening_idx: int,
    agent_a: Path,
    agent_b: Path,
    a_plays_white: bool,
    fen: str,
    base_ms: int,
    increment_ms: int,
    ply_cap: int,
) -> dict[str, Any]:
    white_path, black_path = (agent_a, agent_b) if a_plays_white else (agent_b, agent_a)
    white_name = "v10" if a_plays_white else "v4_9"
    black_name = "v4_9" if a_plays_white else "v10"

    t0 = time.monotonic()
    white_agent = local(white_path)
    black_agent = local(black_path)
    try:
        outcome = play_match(
            white_agent,
            black_agent,
            base_ms,
            increment_ms,
            ply_cap=ply_cap,
            start_fen=fen,
        )
    finally:
        pass

    duration = time.monotonic() - t0

    # Build PGN headers
    pgn = outcome.pgn
    pgn = pgn.replace('[White "?"]', f'[White "{white_name}"]', 1)
    pgn = pgn.replace('[Black "?"]', f'[Black "{black_name}"]', 1)

    # Determine game winner
    if outcome.result == "draw" or outcome.result == "void":
        winner = "draw"
    elif outcome.result == "white":
        winner = white_name
    else:
        winner = black_name

    a_is_winner = winner == "v10"
    b_is_winner = winner == "v4_9"
    is_draw = winner == "draw"

    return {
        "game_idx": game_idx,
        "opening_idx": opening_idx,
        "fen": fen,
        "white_name": white_name,
        "black_name": black_name,
        "a_plays_white": a_plays_white,
        "result": outcome.result,
        "termination": outcome.termination,
        "winner": winner,
        "a_is_winner": a_is_winner,
        "b_is_winner": b_is_winner,
        "is_draw": is_draw,
        "duration": duration,
        "pgn": pgn,
        "white_stderr": white_agent.stderr_tail[-500:] if white_agent.stderr_tail else "",
        "black_stderr": black_agent.stderr_tail[-500:] if black_agent.stderr_tail else "",
    }


def elo_estimate(wins: int, draws: int, losses: int) -> tuple[float, float]:
    n = wins + draws + losses
    if n == 0:
        return 0.0, 0.0
    score = (wins + 0.5 * draws) / n
    score = min(max(score, 1e-6), 1 - 1e-6)
    elo = -400 * math.log10(1 / score - 1)
    w, d, lo = wins / n, draws / n, losses / n
    var = w * (1 - score) ** 2 + d * (0.5 - score) ** 2 + lo * (0 - score) ** 2
    sd = math.sqrt(var / n)
    lo_s = min(max(score - 1.96 * sd, 1e-6), 1 - 1e-6)
    hi_s = min(max(score + 1.96 * sd, 1e-6), 1 - 1e-6)
    lo_e = -400 * math.log10(1 / lo_s - 1)
    hi_e = -400 * math.log10(1 / hi_s - 1)
    return elo, (hi_e - lo_e) / 2


def main() -> None:
    root = _REPO_ROOT
    agent_a = root / "versions" / "v10"
    agent_b = root / "versions" / "v4_9"
    num_games = 40
    base_ms = 120_000
    increment_ms = 500
    workers = 10  # 10 parallel games (20 processes) across 32 threads
    pgn_path = root / "match_40g_v10_vs_v4_9.pgn"

    os.environ["CHESSATHON_INCREMENT_MS"] = str(increment_ms)

    fens = opening_fens()
    jobs = []
    for g in range(num_games):
        op_idx = (g // 2) + 20  # Use openings 21-40
        fen = fens[op_idx % len(fens)]
        a_white = (g % 2 == 0)
        jobs.append((
            g + 1,
            op_idx + 1,
            agent_a,
            agent_b,
            a_white,
            fen,
            base_ms,
            increment_ms,
            PLY_CAP,
        ))

    print(f"=== Starting 40-Game Match: {agent_a.name} vs {agent_b.name} ===", flush=True)
    print(
        f"Time Control: {base_ms / 1000:.0f}s + {increment_ms / 1000:.1f}s | Workers: {workers}",
        flush=True,
    )
    print(f"PGN Destination: {pgn_path}\n", flush=True)

    wins = draws = losses = 0
    terminations: dict[str, int] = {}
    completed_games: list[dict[str, Any]] = []
    start_time = time.monotonic()

    # Clear previous pgn if any
    if pgn_path.exists():
        pgn_path.unlink()

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(play_one_game, *job) for job in jobs]
        for done_count, fut in enumerate(as_completed(futures), 1):
            res = fut.result()
            completed_games.append(res)
            term = res["termination"]
            terminations[term] = terminations.get(term, 0) + 1

            if res["is_draw"]:
                draws += 1
                res_str = "DRAW (1/2-1/2)"
            elif res["a_is_winner"]:
                wins += 1
                res_str = (
                    f"WIN {agent_a.name} (1-0)"
                    if res["a_plays_white"]
                    else f"WIN {agent_a.name} (0-1)"
                )
            else:
                losses += 1
                res_str = (
                    f"WIN {agent_b.name} (1-0)"
                    if not res["a_plays_white"]
                    else f"WIN {agent_b.name} (0-1)"
                )

            side_str = "White" if res["a_plays_white"] else "Black"
            print(
                f"[Finish {done_count:2d}/{num_games}] Game {res['game_idx']:2d} "
                f"(Op #{res['opening_idx']}): {agent_a.name} ({side_str}) vs {agent_b.name} "
                f"-> {res_str} by {term} in {res['duration']:.1f}s",
                flush=True,
            )
            print(
                f"       Running score for {agent_a.name}: +{wins} ={draws} -{losses}",
                flush=True,
            )

            # Write PGN incrementally
            with pgn_path.open("a", encoding="utf-8") as f:
                f.write(res["pgn"] + "\n\n")

    # Match summary
    elapsed = time.monotonic() - start_time
    total = wins + draws + losses
    score_pct = (wins + 0.5 * draws) / total if total else 0.0
    elo, margin = elo_estimate(wins, draws, losses)

    print("\n" + "=" * 60, flush=True)
    print(f"FINAL MATCH RESULT: {agent_a.name} vs {agent_b.name}", flush=True)
    print(
        f"Score for {agent_a.name}: {wins}W - {draws}D - {losses}L ({score_pct:.1%})",
        flush=True,
    )
    print(f"Performance: Elo {elo:+.0f} ± {margin:.0f}", flush=True)
    print(f"Total Match Duration: {elapsed / 60:.1f} minutes", flush=True)
    terms_str = ", ".join(f"{k}: {v}" for k, v in sorted(terminations.items()))
    print(f"Terminations: {terms_str}", flush=True)
    print("=" * 60 + "\n", flush=True)

    failed = {k: v for k, v in terminations.items() if k in FAILED_TERMINATIONS}
    if failed:
        print(f"CRITICAL ENGINE FAILURES DETECTED: {failed}", flush=True)


if __name__ == "__main__":
    main()
