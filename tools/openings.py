"""A neutral opening set for local testing.

Rated games start from curated positions rather than the initial position, so local
matches do the same: each line below is played out and the resulting FEN is a start
position. Every opening is played twice with colours swapped.
"""

import chess

OPENING_LINES: list[str] = [
    "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6",
    "e4 e5 Nf3 Nc6 Bc4 Bc5 c3 Nf6",
    "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6",
    "e4 c5 Nf3 Nc6 d4 cxd4 Nxd4 g6",
    "e4 e6 d4 d5 Nc3 Nf6 Bg5 Be7",
    "e4 e6 d4 d5 e5 c5 c3 Nc6",
    "e4 c6 d4 d5 Nc3 dxe4 Nxe4 Bf5",
    "e4 d5 exd5 Qxd5 Nc3 Qa5 d4 Nf6",
    "e4 d6 d4 Nf6 Nc3 g6 f4 Bg7",
    "e4 Nf6 e5 Nd5 d4 d6 Nf3 Bg4",
    "d4 d5 c4 e6 Nc3 Nf6 Bg5 Be7",
    "d4 d5 c4 c6 Nf3 Nf6 Nc3 dxc4",
    "d4 d5 c4 dxc4 Nf3 Nf6 e3 e6",
    "d4 Nf6 c4 e6 Nc3 Bb4 e3 O-O",
    "d4 Nf6 c4 g6 Nc3 Bg7 e4 d6",
    "d4 Nf6 c4 g6 Nc3 d5 cxd5 Nxd5",
    "d4 Nf6 c4 e6 Nf3 b6 g3 Bb7",
    "d4 Nf6 c4 c5 d5 e6 Nc3 exd5",
    "d4 f5 g3 Nf6 Bg2 e6 Nf3 Be7",
    "d4 d5 Bf4 Nf6 e3 c5 c3 Nc6",
    "c4 e5 Nc3 Nf6 Nf3 Nc6 g3 d5",
    "c4 c5 Nf3 Nf6 Nc3 d5 cxd5 Nxd5",
    "Nf3 d5 g3 Nf6 Bg2 c6 O-O Bf5",
    "e4 e5 Nf3 Nf6 Nxe5 d6 Nf3 Nxe4",
    "e4 e5 Nf3 Nc6 d4 exd4 Nxd4 Bc5",
    "e4 e5 Nc3 Nf6 f4 d5 fxe5 Nxe4",
    "e4 e5 f4 exf4 Nf3 g5 h4 g4",
    "e4 e5 Nf3 Nc6 Bb5 Nf6 O-O Nxe4",
    "e4 c5 Nc3 Nc6 g3 g6 Bg2 Bg7",
    "e4 c5 c3 d5 exd5 Qxd5 d4 Nf6",
    "d4 d5 c4 e6 Nc3 c5 cxd5 exd5",
    "d4 Nf6 Bg5 Ne4 Bf4 c5 f3 Qa5+",
    "e4 e5 Nf3 d6 d4 exd4 Nxd4 Nf6",
    "e4 g6 d4 Bg7 Nc3 d6 Be3 a6",
    "d4 e6 c4 f5 g3 Nf6 Bg2 Bb4+",
    "e4 e5 Bc4 Nf6 d3 c6 Nf3 d5",
    "d4 d5 Nf3 Nf6 e3 e6 Bd3 c5",
    "e4 c5 Nf3 e6 d4 cxd4 Nxd4 a6",
    "b3 e5 Bb2 Nc6 e3 d5 Bb5 Bd6",
    "e4 e5 Nf3 Nc6 Bb5 a6 Bxc6 dxc6",
]


def opening_fens() -> list[str]:
    fens: list[str] = []
    for line in OPENING_LINES:
        board = chess.Board()
        for san in line.split():
            board.push_san(san)
        fens.append(board.fen())
    return fens


if __name__ == "__main__":
    for fen in opening_fens():
        print(fen)
