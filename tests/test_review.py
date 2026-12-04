import chess

from chesscoach.engine import Analysis, win_percent_from_cp
from chesscoach.games import read_games
from chesscoach.review import classify, play_line, review_game

SCHOLARS_MATE = """[Event "Test"]
[White "Alice"]
[Black "Bob"]
[Result "1-0"]

1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7# 1-0
"""


class ScriptedEngine:
    """Returns a fixed analysis per position, keyed by FEN."""

    def __init__(self, analyses):
        self.analyses = analyses
        self.calls = 0

    def analyse(self, board):
        self.calls += 1
        return self.analyses[board.fen()]


def scholars_mate_engine(game):
    m = chess.Move.from_uci
    scripted = [
        Analysis(cp=30, pv=(m("e2e4"),)),
        Analysis(cp=-30, pv=(m("e7e5"),)),
        Analysis(cp=30, pv=(m("g1f3"),)),
        Analysis(cp=0, pv=(m("b8c6"),)),
        Analysis(cp=20, pv=(m("f1c4"),)),
        Analysis(cp=-20, pv=(m("g7g6"), m("h5f3"), m("g8f6"))),  # best: 3... g6
        Analysis(mate=1, pv=(m("h5f7"),)),
    ]
    board = game.board()
    analyses = {board.fen(): scripted[0]}
    for i, move in enumerate(game.mainline_moves()):
        board.push(move)
        if i + 1 < len(scripted):
            analyses[board.fen()] = scripted[i + 1]
    return ScriptedEngine(analyses)


def test_win_percent():
    assert win_percent_from_cp(0) == 50
    assert win_percent_from_cp(300) > win_percent_from_cp(100) > 50
    assert abs(win_percent_from_cp(200) + win_percent_from_cp(-200) - 100) < 1e-9
    assert Analysis(mate=3).win_percent() == 100
    assert Analysis(mate=-2).win_percent() == 0
    assert Analysis(mate=0).win_percent() == 0


def test_classify():
    assert classify(35) == "blunder"
    assert classify(25) == "mistake"
    assert classify(12) == "inaccuracy"
    assert classify(5) == "ok"


def test_review_finds_the_blunder_that_allows_mate():
    game = read_games(SCHOLARS_MATE)[0]
    review = review_game(game, scholars_mate_engine(game))
    assert len(review.moments) == 1
    moment = review.moments[0]
    assert moment.color == chess.BLACK
    assert moment.played == "3... Nf6"
    assert moment.best == "3... g6"
    assert moment.classification == "blunder"
    assert moment.mate_allowed == 1
    text = moment.explanation()
    assert "mate" in text and "4. Qxf7#" in text and text.startswith(("3...Nf6??", "After 3...Nf6??"))
    assert "3...Nf6 4." not in text  # the mating line starts after the blunder
    assert moment.to_dict()["classification"] == "blunder"


def test_review_only_players_moves():
    game = read_games(SCHOLARS_MATE)[0]
    engine = scholars_mate_engine(game)
    review = review_game(game, engine, player=chess.WHITE)
    assert review.moments == []
    assert review.title() == "Alice vs Bob (1-0)"


def test_play_line_extends_through_captures():
    board = chess.Board("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1")
    moves = [chess.Move.from_uci(u) for u in ["e4d5", "e8d7", "d5d6", "d7d6"]]
    _, sans = play_line(board, moves, horizon=1)
    # the first move is a capture, so the line continues one more ply
    assert sans == ["exd5", "Kd7"]


def test_play_line_stops_at_illegal_move():
    board = chess.Board()
    moves = [chess.Move.from_uci("e2e4"), chess.Move.from_uci("e2e4")]
    _, sans = play_line(board, moves)
    assert sans == ["e4"]


def test_describe_move_wording():
    from chesscoach.review import describe_move

    board = chess.Board("4k3/8/8/8/6q1/8/8/4K1R1 w - - 0 1")
    assert describe_move(board, chess.Move.from_uci("g1g4")) == "Rxg4, capturing the queen on g4"
    fork = chess.Board("r3k3/8/8/1N6/8/8/8/4K3 w - - 0 1")
    text = describe_move(fork, chess.Move.from_uci("b5c7"))
    assert text == "Nc7+, giving check and forking the rook on a8 and the king on e8"


def test_compare_facts_reports_only_new_facts():
    from chesscoach.review import compare_facts

    before = chess.Board("4k3/8/8/8/3P4/8/8/4K3 w - - 0 1")  # isolated passed pawn on d4
    m = chess.Move.from_uci
    played_end, _ = play_line(before, [m("e1e2"), m("e8d7")])
    best_end, _ = play_line(before, [m("d4d5"), m("e8e7")])
    allowed, missed = compare_facts(before, played_end, best_end, chess.WHITE)
    assert allowed == []  # the isolated d4 pawn was already there
    assert ("passed_pawn", chess.WHITE, ("d5",)) in [f.key for f in missed]
    assert all(f.beneficiary == chess.WHITE for f in missed)


def test_select_moments_keeps_largest_losses_in_game_order():
    from chesscoach.review import Moment, select_moments

    def moment(ply, loss):
        return Moment(ply, chess.WHITE, chess.STARTING_FEN, "x", "y", 50 + loss, 50, [], [])

    moments = [moment(1, 12), moment(3, 40), moment(5, 15), moment(7, 25)]
    assert [m.ply for m in select_moments(moments, 2)] == [3, 7]
    assert select_moments(moments, None) == moments
