"""chess-concepts-coach: explain chess games in human concepts."""

from .concepts import CHECKERS, CONCEPTS, VOCABULARY, Concept, Fact, find_facts
from .engine import Analysis, Engine, StockfishEngine
from .review import GameReview, Moment, review_game

__all__ = [
    "Analysis", "CHECKERS", "CONCEPTS", "Concept", "Engine", "Fact", "GameReview", "Moment",
    "StockfishEngine", "VOCABULARY", "find_facts", "review_game",
]

__version__ = "0.1.0"
