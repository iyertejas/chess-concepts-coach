"""Integration tests with a real Stockfish; skipped when it is not installed."""

import chess
import pytest

from chesscoach.engine import EngineNotFound, StockfishEngine, find_stockfish
from chesscoach.games import read_games
from chesscoach.review import review_game

from .test_review import SCHOLARS_MATE

try:
    find_stockfish()
    HAVE_STOCKFISH = True
except EngineNotFound:
    HAVE_STOCKFISH = False

pytestmark = pytest.mark.skipif(not HAVE_STOCKFISH, reason="Stockfish not installed")


def test_stockfish_sees_mate_in_one():
    board = chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")
    with StockfishEngine(depth=10) as engine:
        analysis = engine.analyse(board)
    assert analysis.mate == 1
    assert analysis.pv[0] == chess.Move.from_uci("a1a8")


def test_review_with_stockfish():
    game = read_games(SCHOLARS_MATE)[0]
    with StockfishEngine(depth=10) as engine:
        review = review_game(game, engine, player=chess.BLACK)
    blunders = [m for m in review.moments if m.played == "3... Nf6"]
    assert blunders and blunders[0].classification == "blunder"
    assert blunders[0].mate_allowed == 1
