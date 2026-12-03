"""Loading games: PGN text and the Lichess API."""

from __future__ import annotations

import io
from pathlib import Path

import chess
import chess.pgn
import requests

LICHESS_GAMES_URL = "https://lichess.org/api/games/user/{username}"
CHESSCOM_ARCHIVES_URL = "https://api.chess.com/pub/player/{username}/games/archives"
USER_AGENT = "chess-concepts-coach (https://github.com/iyertejas/chess-concepts-coach)"


class PlayerNotFound(RuntimeError):
    pass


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
                        headers={"Accept": "application/x-chess-pgn", "User-Agent": USER_AGENT}, timeout=timeout)
    if response.status_code == 404:
        raise PlayerNotFound(f"No Lichess user called {username!r}.")
    response.raise_for_status()
    return read_games(response.text)


def fetch_chesscom_games(username: str, max_games: int = 5, timeout: float = 30.0,
                         session: requests.Session | None = None) -> list[chess.pgn.Game]:
    """Most recent standard-chess games of a Chess.com user, newest first."""
    http = session or requests
    headers = {"User-Agent": USER_AGENT}
    response = http.get(CHESSCOM_ARCHIVES_URL.format(username=username.lower()), headers=headers, timeout=timeout)
    if response.status_code == 404:
        raise PlayerNotFound(f"No Chess.com user called {username!r}.")
    response.raise_for_status()
    games: list[chess.pgn.Game] = []
    for archive in reversed(response.json().get("archives", [])):  # newest month first
        month = http.get(archive + "/pgn", headers=headers, timeout=timeout)
        month.raise_for_status()
        standard = [g for g in read_games(month.text) if g.headers.get("Variant", "Standard") == "Standard"]
        games.extend(reversed(standard))  # each month's PGN is oldest first
        if len(games) >= max_games:
            break
    return games[:max_games]
