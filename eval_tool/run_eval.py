"""Main CLI tool: runs Chester against calibrated Stockfish, analyzes blunders, and builds reports."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import chess
import chess.pgn
from datetime import datetime

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from eval_tool.blunder_analyzer import BlunderAnalyzer, BlunderRecord
from eval_tool.engine_wrapper import StockfishPlayer, find_stockfish
from eval_tool.report_generator import generate_report
from harness.sandbox import Agent, AgentFailure, local
from tools.openings import opening_fens


def play_game(
    game_id: int,
    agent_dir: Path,
    stockfish_path: Path,
    target_elo: int,
    start_fen: str,
    agent_plays_white: bool,
    base_ms: int = 5000,
    inc_ms: int = 100,
    init_budget_s: float = 60.0,
) -> tuple[str, str, list[str]]:
    """Play a single game between Chester agent and calibrated Stockfish."""
    board = chess.Board(start_fen)
    moves_uci: list[str] = []

    agent: Agent | None = None
    sf: StockfishPlayer | None = None

    white_clock = float(base_ms)
    black_clock = float(base_ms)

    try:
        agent = local(agent_dir)
        agent.start(init_budget_s)

        sf = StockfishPlayer(stockfish_path, elo=target_elo)
        sf.start()

        result = "*"
        termination = "normal"

        while not board.is_game_over(claim_draw=True):
            is_agent_turn = (board.turn == chess.WHITE and agent_plays_white) or (
                board.turn == chess.BLACK and not agent_plays_white
            )
            current_clock = white_clock if board.turn == chess.WHITE else black_clock
            t0 = time.perf_counter()

            if is_agent_turn:
                try:
                    move_str = agent.move(board.fen(), max(1, int(current_clock)))
                except AgentFailure as exc:
                    termination = f"agent_{exc.reason}"
                    result = "0-1" if agent_plays_white else "1-0"
                    break
                except Exception as exc:
                    termination = f"agent_crash: {exc!r}"
                    result = "0-1" if agent_plays_white else "1-0"
                    break
            else:
                try:
                    move_str = sf.move(board, int(current_clock), inc_ms)
                except Exception as exc:
                    termination = f"stockfish_crash: {exc!r}"
                    result = "1-0" if agent_plays_white else "0-1"
                    break

            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            # Clock update
            if board.turn == chess.WHITE:
                white_clock = white_clock - elapsed_ms + inc_ms
                if white_clock < -200:  # 200ms watchdog grace
                    termination = "white_timeout"
                    result = "0-1"
                    break
            else:
                black_clock = black_clock - elapsed_ms + inc_ms
                if black_clock < -200:
                    termination = "black_timeout"
                    result = "1-0"
                    break

            # Legality check
            try:
                move = chess.Move.from_uci(move_str)
                if move not in board.legal_moves:
                    side = "white" if board.turn == chess.WHITE else "black"
                    termination = f"{side}_illegal_move_{move_str}"
                    result = "0-1" if board.turn == chess.WHITE else "1-0"
                    break
            except Exception:
                side = "white" if board.turn == chess.WHITE else "black"
                termination = f"{side}_malformed_move_{move_str}"
                result = "0-1" if board.turn == chess.WHITE else "1-0"
                break

            board.push(move)
            moves_uci.append(move_str)

            if len(moves_uci) >= 300:
                termination = "ply_cap"
                result = "1/2-1/2"
                break

        if result == "*":
            outcome = board.outcome(claim_draw=True)
            if outcome is not None:
                result = outcome.result()
                termination = outcome.termination.name.lower()
            else:
                result = "1/2-1/2"
                termination = "draw"

        # Build full standard PGN
        game_pgn = chess.pgn.Game()
        init_board = chess.Board(start_fen)
        if start_fen != chess.STARTING_FEN:
            game_pgn.setup(init_board)
        game_pgn.headers["Event"] = f"{agent_dir.name} vs Stockfish {target_elo}"
        game_pgn.headers["Site"] = "Local Eval Tool"
        game_pgn.headers["Date"] = datetime.now().strftime("%Y.%m.%d")
        game_pgn.headers["Round"] = str(game_id)
        game_pgn.headers["White"] = agent_dir.name if agent_plays_white else f"Stockfish {target_elo}"
        game_pgn.headers["Black"] = f"Stockfish {target_elo}" if agent_plays_white else agent_dir.name
        game_pgn.headers["Result"] = result
        game_pgn.headers["Termination"] = termination

        node = game_pgn
        for m_uci in moves_uci:
            node = node.add_variation(chess.Move.from_uci(m_uci))

        pgn_str = str(game_pgn)
        return result, termination, moves_uci, pgn_str

    finally:
        if agent is not None:
            agent.stop()
        if sf is not None:
            sf.stop()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run evaluation matches against calibrated Stockfish and document blunders."
    )
    parser.add_argument(
        "--agent",
        type=Path,
        default=_REPO_ROOT / "versions" / "v2_4",
        help="Path to agent directory (default: versions/v2_4)",
    )
    parser.add_argument(
        "--stockfish",
        type=str,
        default=None,
        help="Path to Stockfish binary (default: auto-detected in eval_tool/stockfish/ or PATH)",
    )
    parser.add_argument(
        "--elo",
        type=int,
        default=1950,
        help="Stockfish calibrated Elo rating (e.g. 1800, 1950, 2100; default: 1950)",
    )
    parser.add_argument(
        "--games",
        type=int,
        default=10,
        help="Total games to play (default: 10, pairs of openings with swapped colors)",
    )
    parser.add_argument(
        "--base-ms",
        type=int,
        default=5000,
        help="Base clock time in ms per player (default: 5000 = 5s blitz)",
    )
    parser.add_argument(
        "--inc-ms",
        type=int,
        default=100,
        help="Increment in ms per move (default: 100 = 0.1s)",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=14,
        help="Stockfish depth for post-game blunder analysis (default: 14)",
    )
    parser.add_argument(
        "--blunder-threshold",
        type=int,
        default=100,
        help="Centipawn drop to classify as Blunder (default: 100)",
    )

    args = parser.parse_args()

    agent_path = args.agent.resolve()
    if not (agent_path / "agent.py").is_file():
        print(f"Error: agent.py not found in {agent_path}")
        return 1

    try:
        sf_path = find_stockfish(args.stockfish)
    except FileNotFoundError as err:
        print(f"\n{err}\n")
        return 1

    print("=" * 70)
    print(" AI CHESSATHON ENGINE EVALUATION TOOL")
    print("=" * 70)
    print(f"Agent:          {agent_path.name} ({agent_path})")
    print(f"Opponent:       Stockfish @ {args.elo} Elo")
    print(f"Stockfish Bin:  {sf_path}")
    print(f"Time Control:   {args.base_ms / 1000:.1f}s + {args.inc_ms / 1000:.1f}s")
    print(f"Total Games:    {args.games}")
    print("=" * 70)
    os.environ["CHESSATHON_INCREMENT_MS"] = str(args.inc_ms)

    openings = opening_fens()
    wins = 0
    draws = 0
    losses = 0

    all_blunders: list[BlunderRecord] = []
    all_pgns: list[str] = []
    total_agent_moves = 0

    analyzer = BlunderAnalyzer(sf_path, analysis_depth=args.depth)
    analyzer.start()

    games_dir = _REPO_ROOT / "eval_tool" / "reports" / "games"
    games_dir.mkdir(parents=True, exist_ok=True)
    all_games_file = _REPO_ROOT / "eval_tool" / "reports" / "all_games.pgn"

    try:
        for i in range(args.games):
            opening_idx = (i // 2) % len(openings)
            start_fen = openings[opening_idx]
            agent_plays_white = (i % 2) == 0
            side_str = "White" if agent_plays_white else "Black"

            print(
                f"\n[Game {i+1}/{args.games}] {agent_path.name} ({side_str}) vs Stockfish {args.elo}...",
                end="",
                flush=True,
            )

            result, term, moves, pgn_str = play_game(
                game_id=i + 1,
                agent_dir=agent_path,
                stockfish_path=sf_path,
                target_elo=args.elo,
                start_fen=start_fen,
                agent_plays_white=agent_plays_white,
                base_ms=args.base_ms,
                inc_ms=args.inc_ms,
            )
            all_pgns.append(pgn_str)

            # Save individual PGN
            single_pgn_path = games_dir / f"game_{i+1}.pgn"
            single_pgn_path.write_text(pgn_str, encoding="utf-8")
            # Append to all_games.pgn
            with open(all_games_file, "a", encoding="utf-8") as f:
                f.write(pgn_str + "\n\n")

            # Score tracking
            if result == "1-0":
                if agent_plays_white:
                    wins += 1
                    outcome_str = "WIN (+)"
                else:
                    losses += 1
                    outcome_str = "LOSS (-)"
            elif result == "0-1":
                if agent_plays_white:
                    losses += 1
                    outcome_str = "LOSS (-)"
                else:
                    wins += 1
                    outcome_str = "WIN (+)"
            else:
                draws += 1
                outcome_str = "DRAW (=)"

            print(f" {outcome_str} ({result} by {term}, {len(moves)} plies)")

            # Print PGN for immediate copying
            print("\n" + "-" * 70)
            print(f" [GAME #{i+1} PGN] -> Copy & Paste into https://lichess.org/paste")
            print("-" * 70)
            print(pgn_str)
            print("-" * 70)

            # Analyze blunders for Chester in this game
            target_color = chess.WHITE if agent_plays_white else chess.BLACK
            game_blunders = analyzer.analyze_game(
                game_id=i + 1,
                start_fen=start_fen,
                moves_uci=moves,
                target_color=target_color,
                blunder_threshold_cp=args.blunder_threshold,
            )
            all_blunders.extend(game_blunders)

            # Count agent moves
            total_agent_moves += sum(1 for p in range(len(moves)) if (p % 2 == 0) == agent_plays_white)

            if game_blunders:
                b_count = sum(1 for b in game_blunders if b.severity == "BLUNDER")
                m_count = sum(1 for b in game_blunders if b.severity == "MISTAKE")
                print(f"       -> Harvested: {b_count} blunders, {m_count} mistakes")
            else:
                print("       -> No significant blunders detected")

    finally:
        analyzer.stop()

    print("\n" + "=" * 70)
    print(" MATCH SUMMARY")
    print("=" * 70)
    total_games = wins + draws + losses
    score = (wins + 0.5 * draws) / max(1, total_games)
    print(f"Final Score: +{wins} ={draws} -{losses} ({score:.1%}) over {total_games} games")
    print(f"Total Blunders Harvested: {len(all_blunders)}")

    report_path = generate_report(
        agent_name=agent_path.name,
        opponent_name="Stockfish",
        target_elo=args.elo,
        wins=wins,
        draws=draws,
        losses=losses,
        blunders=all_blunders,
        total_moves=total_agent_moves,
        pgns=all_pgns,
    )
    print(f"\nDetailed Markdown Report generated at:\n  {report_path}")
    print(f"Latest Report link: eval_tool/reports/latest_report.md")
    print(f"Regression EPD suite: eval_tool/reports/blunders.epd")
    print("=" * 70 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
