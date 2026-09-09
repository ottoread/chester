# Evaluation Report: v4_6 vs Stockfish (3100 Elo)
**Generated:** 2026-09-08 23:26:33  
**Match Score:** +2 =3 -0 (70.0%) over 5 games  
**Total Agent Moves Analyzed:** 420  
**Blunders ($\ge 100$ cp drop):** 0  
**Mistakes ($60–99$ cp drop):** 1  

---

## Blunder Summary Table

| # | Game | Move | Side | Played | Best | Eval Drop | Severity | Lichess Link |
|---|---|---|---|---|---|---|---|---|
| 1 | #5 | 28 | White | `d4f4` | **`d3b4`** | -0.12 $\to$ -1.42 (-1.30) | **MISTAKE** | [Analyze on Lichess](https://lichess.org/analysis/4rk2/1p2bppr/p1b2n2/P2p1qBp/3R4/2QN1B2/1PP3RP/1K6_w_-_-_0_32) |

---

## Detailed Blunder Breakdown

### #1: Game 5 — Move 28 (White)
- **Severity:** `MISTAKE` (dropped 1.30 pawns: -0.12 $\to$ -1.42)
- **Played Move:** `d4f4`
- **Stockfish Best Move:** **`d3b4`**
- **Stockfish Line:** `d3b4 h5h4 d4f4 f5d7 b4c6`
- **[Click to Open in Lichess Analysis](https://lichess.org/analysis/4rk2/1p2bppr/p1b2n2/P2p1qBp/3R4/2QN1B2/1PP3RP/1K6_w_-_-_0_32)**
- **FEN:**
  ```text
  4rk2/1p2bppr/p1b2n2/P2p1qBp/3R4/2QN1B2/1PP3RP/1K6 w - - 0 32
  ```

---

## Game PGNs (for Lichess Import)

<details><summary><b>Game #1 PGN (Click to expand)</b></summary>

```pgn
[Event "v4_6 vs Stockfish 3100"]
[Site "Local Eval Tool"]
[Date "2026.09.08"]
[Round "1"]
[White "v4_6"]
[Black "Stockfish 3100"]
[Result "1-0"]
[FEN "r1bqkb1r/1ppp1ppp/p1n2n2/4p3/B3P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 2 5"]
[SetUp "1"]
[Termination "checkmate"]

5. O-O Be7 6. d3 b5 7. Bb3 d6 8. c3 Na5 9. Bc2 c5 10. d4 cxd4 11. cxd4 O-O 12. h3 exd4 13. Nxd4 Re8 14. Re1 Bb7 15. Nf5 Bf8 16. Bg5 Rc8 17. Nd2 Nc6 18. a4 d5 19. axb5 axb5 20. Bd3 Re6 21. Bxb5 dxe4 22. Nc4 h6 23. Bh4 Nb4 24. Qxd8 Rxd8 25. Red1 Rxd1+ 26. Rxd1 Bc6 27. Bxc6 Rxc6 28. Bxf6 Rxf6 29. Ng3 Rc6 30. b3 Re6 31. Rd4 Nc2 32. Rxe4 Rxe4 33. Nxe4 Bb4 34. Nb2 f5 35. Ng3 Nd4 36. Nd3 Bc3 37. b4 Bd2 38. Nf1 Ne2+ 39. Kh1 Bc3 40. Ne3 Nd4 41. Nd5 Ba1 42. Kg1 Kf7 43. Nc5 Nb5 44. Kf1 Bc3 45. Ke2 Bd4 46. Nb3 Ba7 47. Nc5 Bxc5 48. bxc5 Ke6 49. Nb6 f4 50. Kd3 g5 51. f3 Na3 52. h4 Nb1 53. h5 Na3 54. Kc3 Kf5 55. c6 Nb5+ 56. Kc4 Nd6+ 57. Kd5 Ne8 58. Na8 Kf6 59. c7 Nxc7+ 60. Nxc7 Kf5 61. Ne6 g4 62. Nd4+ Kg5 63. Ke5 Kh4 64. Kf5 gxf3 65. Nxf3+ Kg3 66. Ne5 Kxg2 67. Kxf4 Kf1 68. Ng4 Kg2 69. Nxh6 Kg1 70. Ng8 Kg2 71. h6 Kf2 72. h7 Ke1 73. h8=Q Kd2 74. Qb2+ Kd3 75. Ne7 Kc4 76. Nd5 Kd3 77. Qa2 Kd4 78. Qc2 Kxd5 79. Kf5 Kd4 80. Qa4+ Kd5 81. Qb4 Kc6 82. Ke6 Kc7 83. Qb5 Kc8 84. Kd6 Kd8 85. Qb8# 1-0
```

[Import to Lichess](https://lichess.org/paste)

</details>

<details><summary><b>Game #2 PGN (Click to expand)</b></summary>

```pgn
[Event "v4_6 vs Stockfish 3100"]
[Site "Local Eval Tool"]
[Date "2026.09.08"]
[Round "2"]
[White "Stockfish 3100"]
[Black "v4_6"]
[Result "1/2-1/2"]
[FEN "r1bqkb1r/1ppp1ppp/p1n2n2/4p3/B3P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 2 5"]
[SetUp "1"]
[Termination "insufficient_material"]

5. O-O b5 6. Bb3 d6 7. c3 Be7 8. d4 Bg4 9. Re1 Bxf3 10. gxf3 Na5 11. dxe5 dxe5 12. Bc2 Nh5 13. b4 Nc4 14. a4 O-O 15. Qd5 c5 16. axb5 axb5 17. Rxa8 Qxa8 18. Bd3 Qxd5 19. exd5 Nf6 20. bxc5 Bxc5 21. Nd2 Nxd2 22. Bxd2 Bd6 23. Bxb5 Nxd5 24. c4 Rb8 25. Ra1 g6 26. Ra6 Bb4 27. cxd5 Rxb5 28. Bh6 f5 29. Ra8+ Kf7 30. h4 Rxd5 31. Rh8 Ke6 32. Re8+ Be7 33. Bg5 Rd7 34. Bxe7 Rxe7 35. Rf8 Rd7 36. Rb8 Rd4 37. Rb6+ Rd6 38. Rb7 h6 39. Kh2 Ra6 40. Kg2 Kf6 41. Kg3 h5 42. Rc7 Rd6 43. Rb7 g5 44. Rh7 gxh4+ 45. Kxh4 Rd4+ 46. Kxh5 Rf4 47. Rb7 Rxf3 48. Rb6+ Ke7 49. Rb2 e4 50. Kg5 Ke6 51. Rc2 Kd5 52. Re2 Kc4 53. Rb2 Kc5 54. Rc2+ Kd6 55. Rd2+ Rd3 56. Rc2 Rd5 57. Rc8 Rb5 58. Rf8 Rb2 59. f3 Ke7 60. Rf6 e3 61. Rxf5 Ke6 62. Rf8 Rb7 63. Rh8 Rf7 64. Re8+ Re7 65. Rc8 Ke5 66. f4+ Ke4 67. Rc4+ Kd3 68. Rc1 Kd2 69. Rf1 Rg7+ 70. Kf6 e2 71. Rb1 Rg3 72. Ke6 Re3+ 73. Kf6 Rb3 74. Rg1 Rc3 75. f5 Rf3 76. Ke6 Rg3 77. Rb1 Rb3 78. Ra1 Rc3 79. Ra2+ Rc2 80. Ra1 Rc6+ 81. Kf7 Rc1 82. Ra2+ Rc2 83. Ra1 Rc4 84. Kg6 Rg4+ 85. Kf7 Ra4 86. Rb1 Rb4 87. Ra1 Rb3 88. Rh1 Re3 89. Rh2 Kc3 90. Rxe2 Rxe2 91. Kg7 Kd4 92. f6 Ke5 93. f7 Rg2+ 94. Kh7 Rh2+ 95. Kg6 Rh8 96. Kg7 Rd8 97. f8=R Rxf8 98. Kxf8 1/2-1/2
```

[Import to Lichess](https://lichess.org/paste)

</details>

<details><summary><b>Game #3 PGN (Click to expand)</b></summary>

```pgn
[Event "v4_6 vs Stockfish 3100"]
[Site "Local Eval Tool"]
[Date "2026.09.08"]
[Round "3"]
[White "v4_6"]
[Black "Stockfish 3100"]
[Result "1-0"]
[FEN "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2P2N2/PP1P1PPP/RNBQK2R w KQkq - 1 5"]
[SetUp "1"]
[Termination "checkmate"]

5. d4 exd4 6. e5 d5 7. Bb5 Ne4 8. cxd4 Bb6 9. Nc3 Bg4 10. O-O O-O 11. Be3 Nxc3 12. bxc3 Bh5 13. a4 Ba5 14. Rc1 Rb8 15. Be2 f6 16. Re1 Kh8 17. h3 a6 18. g3 Bxf3 19. Bxf3 fxe5 20. dxe5 d4 21. Bd2 dxc3 22. Bxc3 Qxd1 23. Bxd1 Bb6 24. Re2 Rbe8 25. a5 Bxa5 26. Bxa5 Nxa5 27. Rxc7 Rc8 28. Rd7 Rfe8 29. f4 Rcd8 30. Red2 Rc8 31. R2d4 Nc6 32. R4d6 Na5 33. Rd3 b5 34. Ra3 Nc6 35. Rd6 Nb4 36. Bg4 Rc5 37. h4 g6 38. h5 g5 39. Be6 Rc2 40. h6 Rf8 41. Bf7 gxf4 42. gxf4 Nc6 43. Rxa6 Ne7 44. Rd7 Rc1+ 45. Kf2 Rc2+ 46. Kf3 Rc3+ 47. Ke4 Nc6 48. e6 Rc4+ 49. Ke3 Rb8 50. e7 Nxe7 51. Bxc4 Ng6 52. Bd5 Re8+ 53. Kd2 Nh4 54. Raa7 Nf3+ 55. Bxf3 Kg8 56. Bd5+ Kf8 57. Rf7+ Kg8 58. Rg7+ Kf8 59. Raf7# 1-0
```

[Import to Lichess](https://lichess.org/paste)

</details>

<details><summary><b>Game #4 PGN (Click to expand)</b></summary>

```pgn
[Event "v4_6 vs Stockfish 3100"]
[Site "Local Eval Tool"]
[Date "2026.09.08"]
[Round "4"]
[White "Stockfish 3100"]
[Black "v4_6"]
[Result "1/2-1/2"]
[FEN "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2P2N2/PP1P1PPP/RNBQK2R w KQkq - 1 5"]
[SetUp "1"]
[Termination "fifty_moves"]

5. d4 exd4 6. e5 d5 7. Bd3 Ne4 8. cxd4 Bb4+ 9. Bd2 Nxd2 10. Nbxd2 Bg4 11. Bb5 O-O 12. Bxc6 bxc6 13. O-O Bxd2 14. Qxd2 Bxf3 15. gxf3 Qd7 16. Rac1 Rae8 17. Qe3 Re6 18. f4 Rh6 19. Rc3 Qf5 20. Kh1 Rb8 21. Rb3 Rxb3 22. Qxb3 g6 23. Qg3 Qe4+ 24. Kg1 Rh5 25. Rc1 Qxd4 26. Rxc6 Qxb2 27. Rxc7 Qb1+ 28. Kg2 Qe4+ 29. Kf1 Qf5 30. Re7 Qb1+ 31. Kg2 Qe4+ 32. Kf1 Qa4 33. e6 fxe6 34. Kg1 e5 35. Qf3 exf4 36. h4 Qb4 37. Rxa7 Kh8 38. Qd1 Rxh4 39. Ra4 Qb8 40. Qd4+ Kg8 41. Rb4 Qe8 42. Qxd5+ Kg7 43. Qe4 Qxe4 44. Rxe4 g5 45. Kg2 Rg4+ 46. Kh1 Kg6 47. Re6+ Kf7 48. Rd6 f3 49. Rd3 Rf4 50. a4 g4 51. Ra3 h5 52. a5 Ke6 53. Kh2 h4 54. Ra1 Rf7 55. Re1+ Kf5 56. Rc1 Rf6 57. Ra1 Ra6 58. Ra3 Kg5 59. Kg1 Kf4 60. Ra4+ Kf5 61. Ra3 Kg6 62. Ra2 Kh5 63. Ra4 g3 64. fxg3 hxg3 65. Rf4 Rxa5 66. Rxf3 Kg4 67. Rf1 Kh3 68. Rc1 Ra3 69. Re1 Ra2 70. Rf1 Rg2+ 71. Kh1 Rc2 72. Rb1 Rc3 73. Kg1 Rd3 74. Rf1 Rd2 75. Rb1 Rg2+ 76. Kh1 Rf2 77. Re1 Rd2 78. Rc1 Ra2 79. Re1 Rb2 80. Kg1 Rg2+ 81. Kh1 Rf2 82. Rc1 Rf3 83. Rd1 Ra3 84. Re1 Ra2 85. Rb1 Rh2+ 86. Kg1 Re2 87. Ra1 Re3 88. Kh1 Re4 89. Rd1 Re2 90. Rb1 Rc2 91. Ra1 Rh2+ 92. Kg1 Re2 93. Kh1 Rb2 94. Rd1 Rb3 95. Rc1 Rb4 96. Re1 Rd4 97. Rc1 Ra4 98. Re1 Rc4 99. Kg1 Rd4 100. Ra1 Rd5 101. Rc1 Rb5 102. Re1 Rb3 103. Ra1 Rb6 104. Rc1 Re6 105. Rf1 Re5 106. Rc1 Rd5 107. Kh1 Rh5 108. Kg1 Rd5 109. Rb1 Rd2 110. Ra1 Rf2 111. Ra7 Rg2+ 112. Kf1 Rc2 113. Rh7+ Kg4 114. Kg1 Kf3 115. Rf7+ Ke4 1/2-1/2
```

[Import to Lichess](https://lichess.org/paste)

</details>

<details><summary><b>Game #5 PGN (Click to expand)</b></summary>

```pgn
[Event "v4_6 vs Stockfish 3100"]
[Site "Local Eval Tool"]
[Date "2026.09.08"]
[Round "5"]
[White "v4_6"]
[Black "Stockfish 3100"]
[Result "1/2-1/2"]
[FEN "rnbqkb1r/pp2pppp/3p1n2/8/3NP3/8/PPP2PPP/RNBQKB1R w KQkq - 1 5"]
[SetUp "1"]
[Termination "threefold_repetition"]

5. Nc3 a6 6. Qf3 Qc7 7. Be3 Nbd7 8. O-O-O e6 9. g4 Ne5 10. Qg2 Nexg4 11. Bg5 Bd7 12. Be2 Ne5 13. f4 Nc6 14. Rhf1 Be7 15. f5 h6 16. Bh4 Nxd4 17. Rxd4 Kf8 18. a3 exf5 19. exf5 Rd8 20. Kb1 Bc6 21. Bf3 d5 22. Rg1 Rg8 23. Qd2 Qb6 24. a4 Rh8 25. Rg2 h5 26. Ne2 Qc7 27. a5 Re8 28. Nf4 Qe5 29. Qc3 Rh6 30. Bg5 Rh7 31. Nd3 Qxf5 32. Rf4 Qe6 33. h4 Ne4 34. Bxe7+ Rxe7 35. Qd4 g6 36. Ka1 Kg8 37. Nb4 f5 38. c3 Rhg7 39. Bd1 Kh7 40. Ka2 Qe5 41. Qxe5 Rxe5 42. Nd3 Re8 43. Nb4 Re5 44. Nd3 Re6 45. Bb3 Rd6 46. Ne5 Be8 47. Nf3 Re7 48. Ka3 Rc7 49. Bc2 Rc5 50. Ka2 Rxa5+ 51. Kb1 Rc5 52. Rg1 Rc7 53. Kc1 Rc8 54. Rd1 Rdd8 55. Nd4 Rd6 56. Nf3 Rd7 57. Nd4 Re7 58. Nxf5 gxf5 59. Rxf5 Rc5 60. Bd3 Bg6 61. Rff1 Rf7 62. Rxf7+ Bxf7 63. Rf1 Rc7 64. Bc2 Kg7 65. Rd1 Rc6 66. Bb3 Nf6 67. Ba2 b5 68. Kd2 Rd6 69. Bb1 Ne4+ 70. Ke3 Nc5 71. Bf5 Rf6 72. Bc8 Na4 73. Rg1+ Kf8 74. b3 Nc5 75. b4 Rc6 76. bxc5 Rxc8 77. Kd4 Rc6 78. Rh1 Rg6 79. Ra1 Ke8 80. Rf1 Rg4+ 81. Kd3 Rg3+ 82. Kd4 Rg4+ 83. Kd3 Rg6 84. Kd4 1/2-1/2
```

[Import to Lichess](https://lichess.org/paste)

</details>
