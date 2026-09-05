"""Parallel arena: many games from a neutral opening set, with an Elo estimate.

Uses the harness referee and sandbox unchanged, so every game is played through the
same protocol and clock as the platform. Games run in a process pool; each opening
is played twice with colours swapped so the pairing is fair.

    python -m tools.arena_par --agent . --opponent versions/v0 --games 200 --workers 10
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from harness.referee import FAILED_TERMINATIONS, play_match
from harness.rules import PLY_CAP
from harness.sandbox import local
from tools.openings import opening_fens


def play_one(
    agent: Path,
    opponent: Path,
    plays_white: bool,
    fen: str,
    base_ms: int,
    increment_ms: int,
    ply_cap: int,
) -> tuple[bool, str, str, str]:
    white, black = (agent, opponent) if plays_white else (opponent, agent)
    outcome = play_match(
        local(white), local(black), base_ms, increment_ms, ply_cap=ply_cap, start_fen=fen
    )
    names = (agent.name or "agent", opponent.name or "opponent")
    if not plays_white:
        names = (names[1], names[0])
    pgn = outcome.pgn.replace('[White "?"]', f'[White "{names[0]}"]', 1)
    pgn = pgn.replace('[Black "?"]', f'[Black "{names[1]}"]', 1)
    return plays_white, outcome.result, outcome.termination, pgn


def elo_estimate(wins: int, draws: int, losses: int) -> tuple[float, float]:
    """Elo difference and its 95% margin from a W/D/L record."""
    n = wins + draws + losses
    if n == 0:
        return 0.0, 0.0
    score = (wins + 0.5 * draws) / n
    score = min(max(score, 1e-6), 1 - 1e-6)
    elo = -400 * math.log10(1 / score - 1)
    # Variance of the per-game score.
    w, d, lo = wins / n, draws / n, losses / n
    var = w * (1 - score) ** 2 + d * (0.5 - score) ** 2 + lo * (0 - score) ** 2
    sd = math.sqrt(var / n)
    lo_s = min(max(score - 1.96 * sd, 1e-6), 1 - 1e-6)
    hi_s = min(max(score + 1.96 * sd, 1e-6), 1 - 1e-6)
    lo_e = -400 * math.log10(1 / lo_s - 1)
    hi_e = -400 * math.log10(1 / hi_s - 1)
    return elo, (hi_e - lo_e) / 2


def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel arena with an opening set.")
    parser.add_argument("--agent", type=Path, default=Path("."))
    parser.add_argument("--opponent", type=Path, default=Path("versions/v0"))
    parser.add_argument("--games", type=int, default=80)
    parser.add_argument("--base-ms", type=int, default=10_000)
    parser.add_argument("--increment-ms", type=int, default=100)
    parser.add_argument("--ply-cap", type=int, default=PLY_CAP)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--pgn", type=Path, default=None, help="append every game's PGN here")
    args = parser.parse_args()

    agent = args.agent.resolve()
    opponent = args.opponent.resolve()
    # Agents read the increment from the environment (the platform is fixed at 500 ms).
    os.environ["CHESSATHON_INCREMENT_MS"] = str(args.increment_ms)
    fens = opening_fens()
    jobs = []
    for game in range(args.games):
        fen = fens[(game // 2) % len(fens)]
        plays_white = game % 2 == 0
        jobs.append(
            (agent, opponent, plays_white, fen, args.base_ms, args.increment_ms, args.ply_cap)
        )

    wins = draws = losses = 0
    terminations: dict[str, int] = {}
    started = time.monotonic()
    pgns: list[str] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(play_one, *job) for job in jobs]
        for done, future in enumerate(as_completed(futures), 1):
            plays_white, result, termination, pgn = future.result()
            pgns.append(pgn)
            terminations[termination] = terminations.get(termination, 0) + 1
            if result in ("draw", "void"):
                draws += 1
            elif (result == "white") == plays_white:
                wins += 1
            else:
                losses += 1
            elo, margin = elo_estimate(wins, draws, losses)
            print(
                f"[{done}/{args.games}] +{wins} ={draws} -{losses}  "
                f"elo {elo:+.0f} ± {margin:.0f}  ({result} by {termination})",
                flush=True,
            )

    n = wins + draws + losses
    score = (wins + draws / 2) / n if n else 0.0
    elo, margin = elo_estimate(wins, draws, losses)
    print(f"\n{args.agent} vs {args.opponent}: {n} games in {time.monotonic() - started:.0f}s")
    print(f"+{wins} ={draws} -{losses}, score {score:.1%}, elo {elo:+.0f} ± {margin:.0f}")
    print("terminations: " + ", ".join(f"{k} {v}" for k, v in sorted(terminations.items())))
    if args.pgn is not None:
        with args.pgn.open("a", encoding="utf-8") as handle:
            handle.write("\n\n".join(pgns) + "\n\n")
    broken = {k: v for k, v in terminations.items() if k in FAILED_TERMINATIONS}
    if broken:
        print("FAILURES: " + ", ".join(f"{k} {v}" for k, v in broken.items()))
        sys.exit(1)


if __name__ == "__main__":
    main()
