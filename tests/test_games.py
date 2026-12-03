import chess

from chesscoach.cli import main
from chesscoach.games import player_color, read_games

TWO_GAMES = """[Event "A"]
[White "tejas"]
[Black "Someone"]
[Result "1-0"]

1. e4 e5 2. Nf3 1-0

[Event "B"]
[White "Other"]
[Black "Tejas"]
[Result "0-1"]

1. d4 d5 0-1
"""


def test_read_games_and_player_color():
    games = read_games(TWO_GAMES)
    assert len(games) == 2
    assert player_color(games[0], "Tejas") == chess.WHITE
    assert player_color(games[1], "TEJAS") == chess.BLACK
    assert player_color(games[0], "nobody") is None


def test_read_games_empty():
    assert read_games("") == []


def test_cli_facts(capsys):
    assert main(["facts", "4k3/8/8/8/3P4/8/8/4K3 w - - 0 1"]) == 0
    out = capsys.readouterr().out
    assert "[isolated_pawn]" in out and "[passed_pawn]" in out


def test_cli_concepts(capsys):
    assert main(["concepts"]) == 0
    assert "minority_attack" in capsys.readouterr().out
