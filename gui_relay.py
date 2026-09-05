"""Graphical point-and-click assistant to play against Chess.com bots without typing notation.

Usage:
    python gui_relay.py

Place this window side-by-side with your Chess.com browser window:
- When the Chess.com bot moves: click the piece on this board, then click where it moved.
- Our AI engine immediately calculates and shows a green arrow + banner with the move:
  "👉 Play on Chess.com: e2 ➔ e4"
- Replicate the move on Chess.com with your mouse.
- Zero typing or chess notation required!
"""

import contextlib
import sys
import time
from typing import override

import chess
import chess.svg
from PySide6.QtCore import QByteArray, Qt, QThread, Signal
from PySide6.QtGui import QCloseEvent, QColor, QFont, QMouseEvent, QPalette
from PySide6.QtSvgWidgets import QSvgWidget
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

import agent

BOARD_PIXELS = 512


def reset_engine_state() -> None:
    """Clear all module-level persistent state between games."""
    agent.stop_pondering()
    if hasattr(agent, "GAME_HISTORY"):
        agent.GAME_HISTORY.clear()
    if hasattr(agent, "TT"):
        agent.TT.clear()
    if hasattr(agent, "TT_OLD"):
        agent.TT_OLD.clear()
    if hasattr(agent, "killers"):
        for k in agent.killers:
            k[0] = None
            k[1] = None
    if hasattr(agent, "history"):
        agent.history[0] = [0] * 4096
        agent.history[1] = [0] * 4096
    if hasattr(agent, "counter_moves"):
        agent.counter_moves[0] = [None] * 4096
        agent.counter_moves[1] = [None] * 4096


class EngineWorker(QThread):
    """Background worker so the GUI never freezes while the engine thinks."""

    move_ready = Signal(str, float)

    def __init__(self, fen: str, time_left_ms: int, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.fen = fen
        self.time_left_ms = time_left_ms

    def run(self) -> None:
        t0 = time.perf_counter()
        move_uci = agent.get_move(self.fen, self.time_left_ms)
        elapsed = time.perf_counter() - t0
        self.move_ready.emit(move_uci, elapsed)


class ChessBoardWidget(QSvgWidget):
    """Interactive SVG chessboard widget handling mouse clicks."""

    square_clicked = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(BOARD_PIXELS, BOARD_PIXELS)
        self.orientation = chess.WHITE

    @override
    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button().value != 1:  # Left click only
            return
        x = event.position().x()
        y = event.position().y()

        col = int(x // (BOARD_PIXELS / 8))
        row = int(y // (BOARD_PIXELS / 8))

        if not (0 <= col <= 7 and 0 <= row <= 7):
            return

        if self.orientation == chess.WHITE:
            file_idx = col
            rank_idx = 7 - row
        else:
            file_idx = 7 - col
            rank_idx = row

        square = rank_idx * 8 + file_idx
        self.square_clicked.emit(square)


class MainWindow(QMainWindow):
    """Main application window for the Chess.com bot relay."""

    def __init__(self) -> None:
        super().__init__()
        reset_engine_state()
        self.setWindowTitle("AI Chessathon - Visual Relay for Chess.com")
        self.setFixedSize(BOARD_PIXELS + 40, BOARD_PIXELS + 230)

        self.board = chess.Board()
        self.engine_color = chess.WHITE
        self.selected_square: int | None = None
        self.last_engine_move: chess.Move | None = None
        self.time_left_ms = 120_000
        self.increment_ms = 500
        self.worker: EngineWorker | None = None

        self._init_ui()
        self._refresh_board()

        # If engine plays White, trigger first move
        if self.engine_color == self.board.turn:
            self._trigger_engine_think()

    def _init_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(20, 15, 20, 15)
        layout.setSpacing(10)

        # Instruction banner
        self.banner = QLabel("Select color and make moves by clicking squares")
        self.banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.banner.setFont(QFont("Segoe UI", 13, QFont.Weight.Bold))
        self.banner.setStyleSheet(
            "background-color: #27272a; color: #4ade80; border-radius: 8px; "
            "padding: 10px; border: 1px solid #3f3f46;"
        )
        layout.addWidget(self.banner)

        # Chessboard
        self.board_widget = ChessBoardWidget(self)
        self.board_widget.square_clicked.connect(self._on_square_clicked)
        layout.addWidget(self.board_widget, alignment=Qt.AlignmentFlag.AlignCenter)

        # Controls row
        controls_layout = QHBoxLayout()

        self.color_label = QLabel("Engine plays as:")
        self.color_label.setFont(QFont("Segoe UI", 10))
        controls_layout.addWidget(self.color_label)

        self.color_combo = QComboBox()
        self.color_combo.addItems(["White", "Black"])
        self.color_combo.currentIndexChanged.connect(self._on_color_changed)
        controls_layout.addWidget(self.color_combo)

        self.btn_flip = QPushButton("Flip View")
        self.btn_flip.clicked.connect(self._toggle_flip)
        controls_layout.addWidget(self.btn_flip)

        self.btn_undo = QPushButton("Undo Turn")
        self.btn_undo.clicked.connect(self._on_undo)
        controls_layout.addWidget(self.btn_undo)

        self.btn_reset = QPushButton("New Game")
        self.btn_reset.clicked.connect(self._on_reset)
        controls_layout.addWidget(self.btn_reset)

        layout.addLayout(controls_layout)

        # Subtitle helper
        self.status_label = QLabel("Click the bot's piece, then click its destination square.")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_label.setStyleSheet("color: #a1a1aa; font-size: 11px;")
        layout.addWidget(self.status_label)

    def _refresh_board(self) -> None:
        arrows = []
        fill_dict = {}

        if self.selected_square is not None:
            fill_dict[self.selected_square] = "#facc15cc"  # Yellow highlight on selection

        if self.last_engine_move is not None:
            arrows.append(
                chess.svg.Arrow(
                    self.last_engine_move.from_square,
                    self.last_engine_move.to_square,
                    color="#22c55ecc",
                )
            )
            fill_dict[self.last_engine_move.to_square] = "#86efac88"

        svg_bytes = chess.svg.board(
            self.board,
            size=BOARD_PIXELS,
            coordinates=False,
            orientation=self.board_widget.orientation,
            lastmove=self.last_engine_move,
            check=self.board.king(self.board.turn) if self.board.is_check() else None,
            fill=fill_dict,
            arrows=arrows,
        ).encode("utf-8")

        self.board_widget.load(QByteArray(svg_bytes))

    def _on_square_clicked(self, square: int) -> None:
        if self.board.is_game_over():
            return
        if self.board.turn == self.engine_color:
            return  # Wait for engine to finish move

        # If nothing selected yet:
        if self.selected_square is None:
            piece = self.board.piece_at(square)
            if piece and piece.color == self.board.turn:
                self.selected_square = square
                self._refresh_board()
        else:
            # Try to complete move
            move = chess.Move(self.selected_square, square)
            # Check promotion
            if (
                self.board.piece_type_at(self.selected_square) == chess.PAWN
                and (square >> 3 in (0, 7))
            ):
                move = chess.Move(self.selected_square, square, promotion=chess.QUEEN)

            if move in self.board.legal_moves:
                self.board.push(move)
                self.selected_square = None
                self.last_engine_move = None
                self._refresh_board()

                if self.board.is_game_over():
                    self._handle_game_over()
                else:
                    self._trigger_engine_think()
            else:
                # Reselect if user clicked another friendly piece
                piece = self.board.piece_at(square)
                if piece and piece.color == self.board.turn:
                    self.selected_square = square
                else:
                    self.selected_square = None
                self._refresh_board()

    def _trigger_engine_think(self) -> None:
        self.banner.setText("🤖 AI Engine thinking...")
        self.banner.setStyleSheet(
            "background-color: #27272a; color: #38bdf8; border-radius: 8px; "
            "padding: 10px; border: 1px solid #0284c7;"
        )
        self.status_label.setText("Calculating best move...")

        self.worker = EngineWorker(self.board.fen(), self.time_left_ms, parent=self)
        self.worker.move_ready.connect(self._on_engine_move_ready)
        self.worker.start()

    def _on_engine_move_ready(self, move_uci: str, elapsed: float) -> None:
        move = chess.Move.from_uci(move_uci)
        move_san = self.board.san(move)
        from_sq_name = chess.square_name(move.from_square)
        to_sq_name = chess.square_name(move.to_square)

        # Update clock
        elapsed_ms = int(elapsed * 1000)
        self.time_left_ms = max(500, self.time_left_ms - elapsed_ms + self.increment_ms)

        self.board.push(move)
        self.last_engine_move = move
        self._refresh_board()

        self.banner.setText(f"👉 Play on Chess.com: {from_sq_name} ➔ {to_sq_name} ({move_san})")
        self.banner.setStyleSheet(
            "background-color: #14532d; color: #4ade80; border-radius: 8px; "
            "padding: 10px; border: 2px solid #22c55e;"
        )
        self.status_label.setText(
            f"Engine moved in {elapsed:.1f}s. Click the bot's reply on the board when it moves."
        )

        if self.board.is_game_over():
            self._handle_game_over()

    def _handle_game_over(self) -> None:
        res = self.board.result()
        self.banner.setText(f"🏁 Game Over! Result: {res}")
        self.banner.setStyleSheet(
            "background-color: #3f3f46; color: #facc15; border-radius: 8px; "
            "padding: 10px; border: 1px solid #eab308;"
        )
        self.status_label.setText("Click 'New Game' to start again.")

    def _on_color_changed(self, idx: int) -> None:
        self.engine_color = chess.WHITE if idx == 0 else chess.BLACK
        self.board_widget.orientation = self.engine_color
        self._on_reset()

    def _toggle_flip(self) -> None:
        self.board_widget.orientation = not self.board_widget.orientation
        self._refresh_board()

    def _cancel_worker(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            with contextlib.suppress(RuntimeError, TypeError):
                self.worker.move_ready.disconnect()
            agent.stop_flag = True
            self.worker.wait(1000)
            if self.worker.isRunning():
                self.worker.terminate()
                self.worker.wait(500)
            self.worker = None
        agent.stop_flag = False
        agent.stop_pondering()

    def _on_undo(self) -> None:
        self._cancel_worker()
        if len(self.board.move_stack) >= 2:
            self.board.pop()
            self.board.pop()
            self.last_engine_move = None
            self.selected_square = None
            self._refresh_board()
            if hasattr(agent, "GAME_HISTORY"):
                agent.GAME_HISTORY.clear()
                temp_b = chess.Board()
                agent.GAME_HISTORY.add(hash(temp_b._transposition_key()))
                for m in self.board.move_stack:
                    temp_b.push(m)
                    agent.GAME_HISTORY.add(hash(temp_b._transposition_key()))
            self.banner.setText("Undid 1 full turn (your move & engine move)")
            self.banner.setStyleSheet(
                "background-color: #27272a; color: #facc15; border-radius: 8px; padding: 10px;"
            )

    @override
    def closeEvent(self, event: QCloseEvent) -> None:
        self._cancel_worker()
        agent.stop_pondering()
        event.accept()

    def _on_reset(self) -> None:
        self._cancel_worker()
        reset_engine_state()
        self.board.reset()
        self.selected_square = None
        self.last_engine_move = None
        self.time_left_ms = 120_000
        self._refresh_board()
        self.banner.setText("New game started. Click bot's move when ready.")
        self.banner.setStyleSheet(
            "background-color: #27272a; color: #4ade80; border-radius: 8px; padding: 10px;"
        )
        if self.board.turn == self.engine_color:
            self._trigger_engine_think()


def main() -> None:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    # Dark palette
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(24, 24, 27))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(244, 244, 245))
    palette.setColor(QPalette.ColorRole.Base, QColor(39, 39, 42))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(24, 24, 27))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(244, 244, 245))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor(24, 24, 27))
    palette.setColor(QPalette.ColorRole.Text, QColor(244, 244, 245))
    palette.setColor(QPalette.ColorRole.Button, QColor(39, 39, 42))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(244, 244, 245))
    palette.setColor(QPalette.ColorRole.BrightText, QColor(239, 68, 68))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(34, 197, 94))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor(0, 0, 0))
    app.setPalette(palette)

    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
