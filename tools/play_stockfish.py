import sys
import os
import time
from pathlib import Path

# Add repo root to sys.path
sys.path.insert(0, os.path.abspath("."))

import chess
import chess.engine
import chess.pgn
from harness.sandbox import local, AgentFailure
from eval_tool.engine_wrapper import find_stockfish

def play():
    print("=" * 70)
    print("MATCH: Chester (White) vs Stockfish 19 Max Elo (Black)")
    print("Time Control: 120s + 0.5s increment per move")
    print("=" * 70)

    # 1. Setup Stockfish
    sf_path = find_stockfish()
    print(f"Stockfish path: {sf_path}")
    sf_engine = chess.engine.SimpleEngine.popen_uci(str(sf_path))
    sf_engine.configure({
        "Threads": 1,
        "Hash": 128,
        "UCI_LimitStrength": False,
        "Skill Level": 20,
    })
    print("Stockfish configured: Full Strength (Skill Level 20, Unlimited Elo).")

    # 2. Setup Chester agent
    print("Launching Chester agent via sandbox...")
    agent_dir = Path(".")
    chester = local(agent_dir)
    chester.start(90.0)
    print("Chester agent ready.\n")

    # 3. Setup Game
    board = chess.Board()
    white_clock_ms = 120_000.0
    black_clock_ms = 120_000.0
    inc_ms = 500.0

    pgn_game = chess.pgn.Game()
    pgn_game.headers["Event"] = "AI Chessathon Benchmark"
    pgn_game.headers["Site"] = "Local"
    pgn_game.headers["Date"] = time.strftime("%Y.%m.%d")
    pgn_game.headers["White"] = "Chester (v4.9)"
    pgn_game.headers["Black"] = "Stockfish 19 (Max Elo)"
    pgn_game.headers["TimeControl"] = "120+0.5"

    node = pgn_game
    move_num = 1

    termination = "Normal"
    result = "*"

    try:
        while not board.is_game_over(claim_draw=True):
            is_chester = (board.turn == chess.WHITE)
            side_str = "White (Chester)" if is_chester else "Black (Stockfish)"
            current_clock = white_clock_ms if is_chester else black_clock_ms

            t0 = time.perf_counter()

            if is_chester:
                try:
                    move_uci = chester.move(board.fen(), max(1, int(current_clock)))
                except AgentFailure as exc:
                    termination = f"Chester failure: {exc.reason}"
                    result = "0-1"
                    break
                except Exception as exc:
                    termination = f"Chester crash: {exc!r}"
                    result = "0-1"
                    break
            else:
                try:
                    limit = chess.engine.Limit(
                        white_clock=white_clock_ms / 1000.0,
                        black_clock=black_clock_ms / 1000.0,
                        white_inc=inc_ms / 1000.0,
                        black_inc=inc_ms / 1000.0,
                    )
                    sf_res = sf_engine.play(board, limit)
                    if sf_res.move is None:
                        termination = "Stockfish returned no move"
                        result = "1-0"
                        break
                    move_uci = sf_res.move.uci()
                except Exception as exc:
                    termination = f"Stockfish crash: {exc!r}"
                    result = "1-0"
                    break

            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            # Clock deductions
            if is_chester:
                white_clock_ms = white_clock_ms - elapsed_ms + inc_ms
                if white_clock_ms < 0:
                    termination = "Chester flag fall (Time out)"
                    result = "0-1"
                    break
            else:
                black_clock_ms = black_clock_ms - elapsed_ms + inc_ms
                if black_clock_ms < 0:
                    termination = "Stockfish flag fall (Time out)"
                    result = "1-0"
                    break

            # Validate move
            try:
                move = chess.Move.from_uci(move_uci)
            except ValueError:
                termination = f"Illegal move UCI syntax: {move_uci}"
                result = "0-1" if is_chester else "1-0"
                break

            if move not in board.legal_moves:
                termination = f"Illegal move: {move_uci}"
                result = "0-1" if is_chester else "1-0"
                break

            san = board.san(move)
            board.push(move)
            node = node.add_variation(move)

            w_s = white_clock_ms / 1000.0
            b_s = black_clock_ms / 1000.0
            spent_s = elapsed_ms / 1000.0

            if is_chester:
                print(f"{move_num:2d}. {san:<7} (spent {spent_s:4.2f}s, clock {w_s:5.1f}s)", end="", flush=True)
            else:
                print(f" ... {san:<7} (spent {spent_s:4.2f}s, clock {b_s:5.1f}s)", flush=True)
                move_num += 1

        if result == "*":
            if board.is_checkmate():
                result = "0-1" if board.turn == chess.WHITE else "1-0"
                termination = "Checkmate"
            elif board.is_stalemate():
                result = "1/2-1/2"
                termination = "Stalemate"
            elif board.is_insufficient_material():
                result = "1/2-1/2"
                termination = "Insufficient material"
            elif board.can_claim_threefold_repetition():
                result = "1/2-1/2"
                termination = "Threefold repetition"
            elif board.can_claim_fifty_moves():
                result = "1/2-1/2"
                termination = "50-move rule"
            else:
                result = board.result()

    finally:
        print("\nCleaning up engines...")
        try:
            chester.stop()
        except Exception:
            pass
        try:
            sf_engine.quit()
        except Exception:
            pass

    pgn_game.headers["Result"] = result
    pgn_game.headers["Termination"] = termination

    print("\n" + "=" * 70)
    print(f"GAME FINISHED: {result}")
    print(f"Termination: {termination}")
    print(f"Total Moves: {board.fullmove_number}")
    print("=" * 70)

    pgn_path = Path(r"C:\Users\otto\.gemini\antigravity-cli\brain\a796786b-38fc-424c-9a87-d4bf3477b32a\scratch\chester_vs_stockfish_max.pgn")
    with open(pgn_path, "w") as f:
        f.write(str(pgn_game))
    print(f"PGN saved to {pgn_path}")

    print("\nPGN Content:\n")
    print(str(pgn_game))

if __name__ == "__main__":
    play()
