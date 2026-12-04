import io
import json

import chess
import numpy as np

from chesscoach.cli import main
from chesscoach.data import (NUM_PLANES, RULE_LABELS, clean_comment, comments_from_games, encode_board, encode_line,
                             iter_puzzles, rule_labels)
from chesscoach.games import read_games

# 1. e4 e5 2. Qh5 Nc6 3. Bc4, Black to move; Black plays 3... Nf6 and White mates with Qxf7#
PUZZLE_ROW = ("abc12,r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3,g8f6 h5f7,"
              "900,75,95,1000,mateIn1 short opening,https://lichess.org/xyz,Kings_Pawn_Game")
HEADER = "PuzzleId,FEN,Moves,Rating,RatingDeviation,Popularity,NbPlays,Themes,GameUrl,OpeningTags"


def test_encode_board_is_from_the_movers_view():
    board = chess.Board()
    planes = encode_board(board)
    assert planes.shape == (NUM_PLANES, 8, 8) and planes.dtype == np.float32
    assert planes[0, 1].sum() == 8  # our pawns on our second rank
    board.push_san("e4")  # now Black to move: the board is mirrored
    mirrored = encode_board(board)
    assert mirrored[0, 1].sum() == 8  # Black's pawns, seen as "ours" on our second rank
    assert mirrored[6, 4, 4] == 1  # White's e4 pawn appears on e5 from Black's view (ranks flipped)
    assert mirrored[12:16].min() == 1  # all castling rights


def test_encode_board_marks_the_move():
    board = chess.Board()
    board.push_san("e4")
    planes = encode_board(board, chess.Move.from_uci("e7e5"))
    assert planes[17, 1, 4] == 1 and planes[18, 3, 4] == 1  # e7-e5 seen from Black is e2-e4


def test_rule_labels_are_relative_to_the_mover():
    labels = dict(zip(RULE_LABELS, rule_labels(chess.Board("4k3/8/8/8/3P4/8/8/4K3 w - - 0 1"))))
    assert labels["isolated_pawn:us"] == 1 and labels["isolated_pawn:them"] == 0
    black_to_move = dict(zip(RULE_LABELS, rule_labels(chess.Board("4k3/8/8/8/3P4/8/8/4K3 b - - 0 1"))))
    assert black_to_move["isolated_pawn:them"] == 1 and black_to_move["isolated_pawn:us"] == 0


def test_iter_puzzles_with_and_without_header():
    for text in (HEADER + "\n" + PUZZLE_ROW + "\n", PUZZLE_ROW + "\n"):
        puzzles = list(iter_puzzles(io.StringIO(text)))
        assert len(puzzles) == 1
        puzzle = puzzles[0]
        assert puzzle.board.turn == chess.WHITE  # the opponent's move g8f6 has been played
        assert puzzle.solution == [chess.Move.from_uci("h5f7")]
        assert puzzle.themes == ["mateIn1", "short", "opening"] and puzzle.rating == 900
    assert list(iter_puzzles(io.StringIO(PUZZLE_ROW + "\n" + PUZZLE_ROW + "\n"), limit=1))[0].id == "abc12"


ANNOTATED = """[Event "Study: Chapter 1"]
[Site "https://lichess.org/study/abcdefgh"]
[Result "*"]

1. e4 { [%clk 0:05:00] } e5 { Black fights for the centre straight away. } 2. Nf3 { ok } *
"""


def test_comments_from_games():
    rows = comments_from_games(read_games(ANNOTATED))
    assert rows == [{
        "fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        "move": "e5",
        "comment": "Black fights for the centre straight away.",
        "source": "https://lichess.org/study/abcdefgh",
    }]
    assert clean_comment(" [%eval 0.3]  Good  move [%clk 0:01:00] ") == "Good move"


def test_cli_comments_from_pgn(tmp_path):
    pgn = tmp_path / "study.pgn"
    pgn.write_text(ANNOTATED)
    out = tmp_path / "comments.jsonl"
    assert main(["comments", "--pgn", str(pgn), str(out)]) == 0
    assert json.loads(out.read_text().splitlines()[0])["move"] == "e5"


def test_attack_planes():
    planes = encode_board(chess.Board())
    assert planes[19, 2, 4] == 2 and planes[21, 2, 4] == 1  # e3: attacked by our d2 and f2 pawns
    assert planes[19, 2, 5] == 3 and planes[21, 2, 5] == 1  # f3: e2, g2 pawns and the g1 knight
    assert planes[20, 5, 4] == 2 and planes[22, 5, 4] == 1  # e6 from their side
    assert planes[20, 2, 4] == 0  # they attack nothing on our third rank
    assert np.array_equal(planes, np.round(planes))  # whole numbers: safe to store as uint8


def _hanging_from_planes(planes, ours):
    """Recompute 'some non-pawn, non-king piece of one side is hanging' from the encoding alone."""
    own_count, opp_count = (planes[19], planes[20]) if ours else (planes[20], planes[19])
    opp_cheapest = planes[22] if ours else planes[21]
    first = 1 if ours else 7  # knight plane for that side
    for offset, value in enumerate((3, 3, 5, 9)):  # knight, bishop, rook, queen
        here = planes[first + offset] == 1
        if np.any(here & (opp_count > 0) & ((own_count == 0) | (opp_cheapest < value))):
            return 1
    return 0


def test_attack_planes_contain_the_hanging_piece_rule():
    import random

    random.seed(7)
    names = RULE_LABELS
    checked = 0
    for _ in range(40):
        board = chess.Board()
        for _ in range(random.randint(10, 60)):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(random.choice(moves))
            planes = encode_board(board)
            labels = dict(zip(names, rule_labels(board)))
            assert _hanging_from_planes(planes, True) == labels["hanging_piece:us"], board.fen()
            assert _hanging_from_planes(planes, False) == labels["hanging_piece:them"], board.fen()
            checked += 1
    assert checked > 500


def test_pawn_reach_and_mobility_planes():
    planes = encode_board(chess.Board())
    assert planes[23].sum() == 48 and planes[23, 2:].min() == 1  # our pawns could reach ranks 3-8
    assert planes[24].sum() == 48 and planes[24, :6].min() == 1  # theirs, ranks 1-6
    assert planes[25].sum() == 20 and planes[26].sum() == 20  # 20 moves each
    assert planes[25, 3, 4] == 1 and planes[25, 2, 5] == 2  # e4: e2-e4; f3: f2-f3 and Ng1-f3
    # Black's e5 pawn attacks d4 now and can never attack c4.
    board = chess.Board("4k3/8/8/4p3/3P4/8/8/4K3 w - - 0 1")
    planes = encode_board(board)
    assert planes[24, 3, 3] == 1 and planes[24, 3, 2] == 0  # d4 yes, c4 no
    assert np.array_equal(planes, np.round(planes))


def test_encode_line_keeps_one_point_of_view():
    board = chess.Board()
    moves = [chess.Move.from_uci(u) for u in ("e2e4", "e7e5", "g1f3")]
    line = encode_line(board, moves, steps=4)
    assert line.shape == (4 * NUM_PLANES, 8, 8)
    first, second = line[:NUM_PLANES], line[NUM_PLANES:2 * NUM_PLANES]
    assert np.array_equal(first, encode_board(board, moves[0]))
    assert second[0, 3, 4] == 1  # our (White's) e-pawn on e4, not mirrored although Black is to move
    assert second[17, 6, 4] == 1 and second[18, 4, 4] == 1  # Black's reply e7-e5, unmirrored
    short = encode_line(board, moves[:1], steps=4)
    assert short[NUM_PLANES:2 * NUM_PLANES, 0, 3, 4] == 1  # position after e4 is still shown
    assert short[2 * NUM_PLANES:].max() == 0  # nothing after the end of the line
