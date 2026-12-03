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


class FakeResponse:
    def __init__(self, status_code=200, text="", data=None):
        self.status_code, self.text, self._data = status_code, text, data

    def json(self):
        return self._data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class FakeSession:
    def __init__(self, routes):
        self.routes = routes

    def get(self, url, **kwargs):
        return self.routes.get(url, FakeResponse(404))


def _pgn(white, black, moves, variant=None):
    extra = f'[Variant "{variant}"]\n' if variant else ""
    return f'[White "{white}"]\n[Black "{black}"]\n[Result "*"]\n{extra}\n{moves} *\n\n'


def test_fetch_chesscom_games_newest_first():
    from chesscoach.games import CHESSCOM_ARCHIVES_URL, fetch_chesscom_games

    base = "https://api.chess.com/pub/player/me/games"
    routes = {
        CHESSCOM_ARCHIVES_URL.format(username="me"): FakeResponse(data={"archives": [f"{base}/2026/10", f"{base}/2026/11"]}),
        f"{base}/2026/11/pgn": FakeResponse(text=_pgn("Me", "A", "1. e4") + _pgn("B", "Me", "1. d4")
                                              + _pgn("Me", "C", "1. c4", variant="Chess960")),
        f"{base}/2026/10/pgn": FakeResponse(text=_pgn("Me", "D", "1. Nf3")),
    }
    games = fetch_chesscom_games("Me", max_games=3, session=FakeSession(routes))
    assert [g.headers["White"] + "-" + g.headers["Black"] for g in games] == ["B-Me", "Me-A", "Me-D"]


def test_missing_players_raise_clear_errors():
    import pytest

    from chesscoach.games import PlayerNotFound, fetch_chesscom_games, fetch_lichess_games

    with pytest.raises(PlayerNotFound):
        fetch_chesscom_games("ghost", session=FakeSession({}))
    with pytest.raises(PlayerNotFound):
        fetch_lichess_games("ghost", session=FakeSession({}))
