"""Engine interface and a Stockfish implementation.

Everything else in the package talks to an :class:`Engine`, so tests can use a
scripted fake and the app can later swap in other engines.
"""

from __future__ import annotations

import math
import os
import shutil
from dataclasses import dataclass
from typing import Protocol

import chess
import chess.engine


def win_percent_from_cp(cp: float) -> float:
    """Winning chances (0 to 100) for the side with a ``cp`` centipawn advantage.

    Uses the logistic curve Lichess fits to rated games.
    """
    return 50 + 50 * (2 / (1 + math.exp(-0.00368208 * cp)) - 1)


@dataclass(frozen=True)
class Analysis:
    """Engine verdict on a position, from the point of view of the side to move.

    ``mate`` is the number of moves to mate: positive if the side to move mates,
    negative or zero if it gets mated. ``pv`` is the principal variation.
    """

    cp: int | None = None
    mate: int | None = None
    pv: tuple[chess.Move, ...] = ()

    def win_percent(self) -> float:
        if self.mate is not None:
            return 100.0 if self.mate > 0 else 0.0
        return win_percent_from_cp(self.cp or 0)


class Engine(Protocol):
    def analyse(self, board: chess.Board) -> Analysis: ...


class EngineNotFound(RuntimeError):
    pass


def find_stockfish(path: str | None = None) -> str:
    candidate = path or os.environ.get("STOCKFISH_PATH") or shutil.which("stockfish")
    if candidate is None and os.path.exists("/usr/games/stockfish"):
        candidate = "/usr/games/stockfish"
    if candidate is None:
        raise EngineNotFound(
            "Stockfish not found. Install it (e.g. `brew install stockfish` or `apt install stockfish`) "
            "or set STOCKFISH_PATH."
        )
    return candidate


class StockfishEngine:
    """Stockfish over UCI. Use as a context manager so the process is closed."""

    def __init__(self, path: str | None = None, depth: int = 16, threads: int = 1, hash_mb: int = 64):
        self._engine = chess.engine.SimpleEngine.popen_uci(find_stockfish(path))
        self._engine.configure({"Threads": threads, "Hash": hash_mb})
        self._limit = chess.engine.Limit(depth=depth)

    def analyse(self, board: chess.Board) -> Analysis:
        info = self._engine.analyse(board, self._limit)
        score = info["score"].pov(board.turn)
        pv = tuple(info.get("pv", ()))
        if score.is_mate():
            return Analysis(mate=score.mate(), pv=pv)
        return Analysis(cp=score.score(), pv=pv)

    def close(self) -> None:
        self._engine.quit()

    def __enter__(self) -> "StockfishEngine":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
