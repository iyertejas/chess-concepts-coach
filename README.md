# chess-concepts-coach

Engines know the best move but can't say why. This project explains chess games in **human concepts** (isolated pawns, outposts, pins, back-rank weaknesses, plans) and aims to teach each player the concepts that hold them back.

Every explanation is grounded: the engine decides what was good or bad, and each concept the app mentions is checked on the board by a rule. Nothing is left to an LLM's imagination.

**Status:** v0. A command-line tool that reviews your games and an extraction pilot for learning concepts from human commentary. No trained models yet; see the [roadmap](#roadmap).

## What it does now

- **Review games.** Fetch your Lichess games (or read a PGN), find the critical moments with Stockfish, and explain each one with verified facts: what your move allowed, what the best move would have achieved, and the lines that show it.
- **List concepts in a position.** Run the rule-based checkers on any position.
- **Label commentary (pilot).** Use an LLM to translate human chess comments into the concept vocabulary, then keep only the labels that are true on the board.

Illustrative output (the exact numbers depend on Stockfish and its search depth):

```
== Alice vs Bob (1-0) ==
Reviewing Black's moves.

3... Nf6: blunder (45% -> 0%)
  3... Nf6 was a blunder: Black's winning chances went from 45% to 0%. It allows mate in 1: Qxf7#.
  Better was 3... g6 (g6 Qf3 Nf6).
```

## Install

You need Python 3.10+ and [Stockfish](https://stockfishchess.org/download/) (`brew install stockfish`, `apt install stockfish`, or set `STOCKFISH_PATH`).

```bash
git clone https://github.com/iyertejas/chess-concepts-coach.git
cd chess-concepts-coach
pip install -e ".[dev]"
```

## Usage

```bash
# Review your 5 most recent Lichess games (blitz, rapid, classical)
chesscoach review --lichess <username>

# Review games from a PGN file, only the moves of one player
chesscoach review --pgn examples/scholars_mate.pgn --player Bob

# Options: --max-games N, --depth D (Stockfish depth, default 16),
#          --threshold T (min drop in winning chances, default 10 points), --json

# Concepts present in a position
chesscoach facts "4k3/8/3p4/4p3/4P3/5N2/8/4K3 w - - 0 1"

# The concept vocabulary
chesscoach concepts

# Label commentary with concepts (needs ANTHROPIC_API_KEY)
chesscoach extract examples/comments.jsonl labels.jsonl
```

## How it works

**Concepts** (`src/chesscoach/concepts.py`). A fixed vocabulary of human chess ideas. Concepts that can be checked by rule (18 so far: tactics, king safety, development, pawn structure, squares, pieces) have a checker that returns *facts*: instances of the concept with the squares involved. Plans and dynamic ideas (minority attack, initiative, prophylaxis, ...) are in the vocabulary for labelling commentary but have no rule.

**Review** (`src/chesscoach/review.py`). Winning chances come from the engine's evaluation via the logistic curve Lichess uses. A move is a critical moment if it loses at least 10 percentage points against the engine's best move (inaccuracy 10, mistake 20, blunder 30). The explanation follows two lines from the position before the move (the move played and the engine's best move, each continued with best play for a few moves, longer while captures and checks continue) and compares the concept facts at the end of each.

**Extraction** (`src/chesscoach/extract.py`). The LLM only reads the comment and translates it into the vocabulary; it never judges the position. Each label is then checked against the board: verified labels are kept, labels for concepts without a rule are kept unchecked, and false labels are dropped.

## Roadmap

The full design has three stages:

1. **Human concepts.** Learn to recognise concepts from positions, trained on labels extracted from human commentary (Lichess studies, annotated games). The model sees the board plus engine information and a pretrained encoder, because human concepts carry calculation and experience that a bare board does not show.
2. **Concept policy.** A model that chooses moves *only* through concepts: it writes a short thought in concept terms, then a move. Warm start by imitating commentated games, then reinforcement learning with Stockfish scores as rewards. Its explanations are faithful by construction, and where it disagrees with the engine is where the best lessons are.
3. **Teaching loop.** A model of the individual player (based on Maia), a weakness profile by concept with uncertainty, and a bandit that chooses which concept to teach next.

Next milestones:

- [ ] Extraction pilot on a few hundred real comments; check precision by hand
- [ ] Audit commentary sources (Lichess studies, GameKnot) for volume, licence and content
- [ ] Stage 1 prototype: concept model trained on extracted labels
- [ ] Stage 2 prototype on endgames with a small vocabulary
- [ ] Web interface: review, profile and train screens

## Development

```bash
pytest
```

Tests use a scripted engine, so they run without Stockfish; the Stockfish integration tests are skipped if it is not installed. CI runs everything on GitHub Actions with Stockfish installed.
