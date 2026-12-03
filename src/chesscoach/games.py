"""Loading games: PGN text and the Lichess API."""

from __future__ import annotations

import io
from pathlib import Path

import chess
import chess.pgn
import requests

LICHESS_GAMES_URL = "https://lichess.org/api/games/user/{username}"


def read_games(text: str) -> list[chess.pgn.Game]:
    """All games in a PGN string."""
    handle = io.StringIO(text)
    games = []
    while (game := chess.pgn.read_game(handle)) is not None:
        games.append(game)
    return games


def read_pgn_file(path: str | Path) -> list[chess.pgn.Game]:
    return read_games(Path(path).read_text(encoding="utf-8"))


def player_color(game: chess.pgn.Game, name: str) -> chess.Color | None:
    """The colour ``name`` played in ``game`` (case-insensitive), or None."""
    name = name.lower()
    if game.headers.get("White", "").lower() == name:
        return chess.WHITE
    if game.headers.get("Black", "").lower() == name:
        return chess.BLACK
    return None


def fetch_lichess_games(username: str, max_games: int = 5,
                        perf_types: tuple[str, ...] = ("blitz", "rapid", "classical"),
                        timeout: float = 30.0, session: requests.Session | None = None) -> list[chess.pgn.Game]:
    """Most recent games of a Lichess user, newest first."""
    params = {
        "max": max_games,
        "perfType": ",".join(perf_types),
        "moves": "true",
        "tags": "true",
        "clocks": "false",
        "evals": "false",
        "opening": "true",
    }
    http = session or requests
    response = http.get(LICHESS_GAMES_URL.format(username=username), params=params,
                        headers={"Accept": "application/x-chess-pgn"}, timeout=timeout)
    response.raise_for_status()
    return read_games(response.text)
