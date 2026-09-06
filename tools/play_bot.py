"""Interactive CLI assistant to play your engine against Chess.com bots in real time.

Usage:
    python play_bot.py

You can choose your engine's color (White or Black) and enter the Chess.com bot's
moves in either standard notation (e.g., e4, Nf3, O-O, exd5) or UCI (e2e4, g1f3).
The script displays the engine's move to play on Chess.com and maintains the board state.
"""

import sys
import time

import chess
import chess.pgn

import agent


def format_board(board: chess.Board) -> str:
    """Return a clean ASCII chessboard with rank and file coordinates."""
    lines = []
    board_str = str(board)
    rows = board_str.split("\n")
    lines.append("    a b c d e f g h")
    lines.append("  +-----------------+")
    for i, row in enumerate(rows):
        rank = 8 - i
        lines.append(f"{rank} | {row} | {rank}")
    lines.append("  +-----------------+")
    lines.append("    a b c d e f g h")
    return "\n".join(lines)


def parse_player_move(board: chess.Board, text: str) -> chess.Move | None:
    """Parse move text supporting SAN (e4, Nf3, O-O) or UCI (e2e4, g1f3)."""
    cleaned = text.strip()
    if not cleaned:
        return None

    # Try SAN first
    try:
        move = board.parse_san(cleaned)
        return move
    except ValueError:
        pass

    # Try UCI next
    try:
        move = chess.Move.from_uci(cleaned.lower())
        if move in board.legal_moves:
            return move
    except ValueError:
        pass

    return None


def main() -> None:
    print("=" * 60)
    print("  AI Chessathon Engine vs Chess.com Bot Relay")
    print("=" * 60)
    print("Open your game against a Chess.com bot in your browser.")
    print("Commands during game: 'undo', 'fen', 'quit'\n")

    # Select color
    while True:
        choice = input("Is our AI engine playing as White or Black? (w/b) [w]: ").strip().lower()
        if choice in ("", "w", "white"):
            engine_color = chess.WHITE
            break
        elif choice in ("b", "black"):
            engine_color = chess.BLACK
            break
        print("Please enter 'w' for White or 'b' for Black.")

    # Select time control
    time_left_ms = 120_000
    increment_ms = 500

    board = chess.Board()
    game = chess.pgn.Game()
    game.headers["Event"] = "Engine vs Chess.com Bot"
    game.headers["White"] = "Our AI Engine" if engine_color == chess.WHITE else "Chess.com Bot"
    game.headers["Black"] = "Chess.com Bot" if engine_color == chess.WHITE else "Our AI Engine"
    node: chess.pgn.GameNode = game

    print("\nStarting game! Board state:")
    print(format_board(board))

    while not board.is_game_over():
        if board.turn == engine_color:
            print(f"\n[AI Engine thinking... (clock: {time_left_ms / 1000:.1f}s)]")
            t0 = time.perf_counter()
            move_uci = agent.get_move(board.fen(), time_left_ms)
            elapsed_s = time.perf_counter() - t0

            # Deduct elapsed time and add increment
            elapsed_ms = int(elapsed_s * 1000)
            time_left_ms = max(500, time_left_ms - elapsed_ms + increment_ms)

            move = chess.Move.from_uci(move_uci)
            move_san = board.san(move)
            node = node.add_variation(move)
            board.push(move)

            print(f"\n>>> PLAY THIS MOVE ON CHESS.COM:  {move_san}  (UCI: {move_uci})")
            print(f"    (Time taken: {elapsed_s:.2f}s | Clock left: {time_left_ms / 1000:.1f}s)")
            print("\n" + format_board(board))
        else:
            bot_color_name = "Black" if engine_color == chess.WHITE else "White"
            while True:
                user_input = input(f"\nEnter {bot_color_name}'s move on Chess.com: ").strip()
                if user_input.lower() == "quit":
                    agent.stop_pondering()
                    print("Game ended by user.")
                    sys.exit(0)
                if user_input.lower() == "fen":
                    print("Current FEN:", board.fen())
                    continue
                if user_input.lower() == "undo":
                    if len(board.move_stack) >= 2:
                        agent.stop_pondering()
                        board.pop()
                        board.pop()
                        if hasattr(agent, "GAME_HISTORY"):
                            agent.GAME_HISTORY.clear()
                            temp_b = chess.Board()
                            agent.GAME_HISTORY.add(hash(temp_b._transposition_key()))
                            for m in board.move_stack:
                                temp_b.push(m)
                                agent.GAME_HISTORY.add(hash(temp_b._transposition_key()))
                        print("Undid 1 full turn (both engine and bot moves).")
                        print(format_board(board))
                    else:
                        print("Cannot undo at the start of the game.")
                    continue

                parsed_move = parse_player_move(board, user_input)
                if parsed_move is not None:
                    node = node.add_variation(parsed_move)
                    board.push(parsed_move)
                    print(format_board(board))
                    break
                else:
                    print(f"Invalid move '{user_input}'. Try 'e4', 'Nf3', 'O-O' or 'e2e4'.")

    # Game finished
    outcome = board.outcome()
    result = board.result()
    print("\n" + "=" * 60)
    print(f"  GAME OVER: Result {result}")
    if outcome:
        print(f"  Termination: {outcome.termination.name}")
    print("=" * 60)

    # Save PGN
    save = input("\nSave game PGN to 'vs_bot_game.pgn'? (y/n) [y]: ").strip().lower()
    if save in ("", "y", "yes"):
        with open("vs_bot_game.pgn", "w", encoding="utf-8") as f:
            print(game, file=f, end="\n\n")
        print("PGN saved to vs_bot_game.pgn! You can paste it into Chess.com Game Review.")


if __name__ == "__main__":
    main()
