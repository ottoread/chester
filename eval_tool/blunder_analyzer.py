"""Analyzes games with full-strength Stockfish to detect and categorize blunders."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import chess
import chess.engine


@dataclass
class BlunderRecord:
    game_id: int
    ply: int
    move_number: int
    side: str
    fen: str
    played_move: str
    best_move: str
    eval_before_cp: int | None
    eval_after_cp: int | None
    swing_cp: int
    severity: str  # "BLUNDER", "MISTAKE", "INACCURACY"
    pv_uci: list[str]
    lichess_url: str


class BlunderAnalyzer:
    """Uses full-strength Stockfish to analyze each move made by our agent."""

    def __init__(
        self,
        executable: Path,
        analysis_depth: int = 14,
        threads: int = 2,
    ) -> None:
        self.executable = executable
        self.analysis_depth = analysis_depth
        self.threads = threads
        self.engine: chess.engine.SimpleEngine | None = None

    def start(self) -> None:
        self.engine = chess.engine.SimpleEngine.popen_uci(str(self.executable))
        self.engine.configure(
            {
                "Threads": self.threads,
                "UCI_LimitStrength": False,  # Full strength for analysis
            }
        )

    def stop(self) -> None:
        if self.engine is not None:
            try:
                self.engine.quit()
            except Exception:
                pass
            self.engine = None

    def analyze_game(
        self,
        game_id: int,
        start_fen: str,
        moves_uci: list[str],
        target_color: chess.Color,
        blunder_threshold_cp: int = 100,
        mistake_threshold_cp: int = 60,
    ) -> list[BlunderRecord]:
        """Analyze all moves made by target_color in this game and return detected blunders."""
        if self.engine is None:
            raise RuntimeError("Analyzer engine not started")

        records: list[BlunderRecord] = []
        board = chess.Board(start_fen)

        for ply, move_uci in enumerate(moves_uci):
            is_target_turn = board.turn == target_color
            fen_before = board.fen()
            move = chess.Move.from_uci(move_uci)

            if is_target_turn:
                # 1. Ask Stockfish for the best move in this position
                raw_info = self.engine.analyse(
                    board,
                    chess.engine.Limit(depth=self.analysis_depth),
                )
                info = raw_info[0] if isinstance(raw_info, list) else raw_info
                best_move = info.get("pv", [move])[0]
                score_before = info.get("score")

                # Score from perspective of target_color
                score_before_val: int = 0
                if score_before is not None:
                    pov = score_before.pov(target_color)
                    if pov.is_mate():
                        m = pov.mate()
                        if m is not None:
                            if m > 0:
                                score_before_val = 30000 - abs(m) * 100
                            elif m < 0:
                                score_before_val = -30000 + abs(m) * 100
                            else:
                                score_before_val = 30000  # Mate delivered
                    else:
                        score_before_val = pov.score() or 0

                # 2. Push the played move and evaluate position after
                board.push(move)
                raw_info_after = self.engine.analyse(
                    board,
                    chess.engine.Limit(depth=self.analysis_depth),
                )
                info_after = raw_info_after[0] if isinstance(raw_info_after, list) else raw_info_after
                score_after = info_after.get("score")
                score_after_val: int = 0
                if score_after is not None:
                    pov_after = score_after.pov(target_color)
                    if pov_after.is_mate():
                        m = pov_after.mate()
                        if m is not None:
                            if m > 0:
                                score_after_val = 30000 - abs(m) * 100
                            elif m < 0:
                                score_after_val = -30000 + abs(m) * 100
                            else:
                                score_after_val = 30000  # Mate delivered
                    else:
                        score_after_val = pov_after.score() or 0

                # 3. Calculate winning chance drop (Lichess model)
                # This correctly prevents flagging moves in already dead-lost or dead-won games.
                import math

                def to_win_chances(val: int) -> float:
                    if val >= 25000:
                        return 1.0
                    if val <= -25000:
                        return 0.0
                    return 1.0 / (1.0 + math.exp(-0.00368208 * val))

                win_before = to_win_chances(score_before_val)
                win_after = to_win_chances(score_after_val)
                win_drop = max(0.0, win_before - win_after)

                # Swing in centipawns for reporting
                swing = max(0, score_before_val - score_after_val)
                if move == best_move:
                    swing = 0
                    win_drop = 0.0

                severity = None
                # If Chester played the #1 Stockfish move, it cannot be a blunder or mistake
                if move != best_move:
                    # Blunder: win chances drop by >= 20%, or allowed a forced mate from an alive position
                    if win_drop >= 0.20 or (score_before_val > -300 and score_after_val <= -28000):
                        severity = "BLUNDER"
                    # Mistake: win chances drop by 10% to 20%
                    elif win_drop >= 0.10:
                        severity = "MISTAKE"

                if severity:
                    pv_list = [m.uci() for m in info.get("pv", [])]
                    lichess_fen = fen_before.replace(" ", "_")
                    lichess_url = f"https://lichess.org/analysis/{lichess_fen}"

                    move_num = (ply // 2) + 1
                    side_str = "White" if target_color == chess.WHITE else "Black"

                    records.append(
                        BlunderRecord(
                            game_id=game_id,
                            ply=ply,
                            move_number=move_num,
                            side=side_str,
                            fen=fen_before,
                            played_move=move_uci,
                            best_move=best_move.uci(),
                            eval_before_cp=score_before_val,
                            eval_after_cp=score_after_val,
                            swing_cp=swing,
                            severity=severity,
                            pv_uci=pv_list[:5],
                            lichess_url=lichess_url,
                        )
                    )
            else:
                board.push(move)

        return records
