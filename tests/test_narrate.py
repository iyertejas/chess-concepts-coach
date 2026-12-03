import chess

from chesscoach.games import read_games
from chesscoach.narrate import build_prompt, check_narration, narrate
from chesscoach.review import review_game

from .test_review import SCHOLARS_MATE, scholars_mate_engine

GOOD = ("3... Nf6 develops a piece but walks straight into Qxf7#: the queen on h5 and the bishop on c4 "
        "both hit f7, and nothing defends it. The calm 3... g6 kicks the queen first, and after Qf3 Nf6 "
        "Black is perfectly fine.")


def blunder():
    game = read_games(SCHOLARS_MATE)[0]
    return review_game(game, scholars_mate_engine(game)).moments[0]


def scripted_llm(*answers):
    prompts = []

    def llm(prompt):
        prompts.append(prompt)
        return answers[min(len(prompts), len(answers)) - 1]

    llm.prompts = prompts
    return llm


def test_good_commentary_passes_the_checks():
    assert check_narration(GOOD, blunder()) == []


def test_invented_move_is_caught():
    problems = check_narration("After Nf6 White could also play Nd5.", blunder())
    assert any("Nd5" in p for p in problems)


def test_piece_on_wrong_square_is_caught():
    problems = check_narration("The knight on e4 is the problem.", blunder())
    assert any("knight on e4" in p for p in problems)


def test_unsupported_material_claim_is_caught():
    moment = blunder()
    moment.mate_allowed = None
    moment.material_swing = 0
    problems = check_narration("Nf6 loses a pawn.", moment)
    assert any("material" in p for p in problems)


def test_narrate_retries_with_feedback_then_succeeds():
    llm = scripted_llm("Nd5 was the move.", GOOD)
    narration = narrate(blunder(), llm)
    assert narration.text == GOOD and not narration.fallback
    assert len(llm.prompts) == 2
    assert "problems" in llm.prompts[1] and "Nd5" in llm.prompts[1]


def test_narrate_falls_back_to_template():
    moment = blunder()
    narration = narrate(moment, scripted_llm("Nd5 was the move."))
    assert narration.fallback
    assert narration.text == moment.explanation()
    assert narration.problems


def test_prompt_contains_evidence():
    prompt = build_prompt(blunder())
    assert "Qxf7#" in prompt and "g6" in prompt and "Black" in prompt


def test_empty_or_cut_off_commentary_is_rejected():
    assert check_narration("   ", blunder()) == ["the commentary is empty"]
    assert "the commentary stops mid-sentence" in check_narration("After 3... g6 Black is", blunder())


def test_wrong_piece_names_are_caught():
    moment = blunder()
    assert any("no bishop on h5" in p for p in check_narration("The h5 bishop eyes f7.", moment))
    problems = check_narration("White plays Qxf7#, grabbing the knight.", moment)
    assert "Qxf7 captures a pawn, not a knight" in problems
    problems = check_narration("White grabs the knight with Qxf7#.", moment)
    assert "Qxf7 captures a pawn, not a knight" in problems
    assert check_narration("White plays Qxf7#, grabbing the pawn.", moment) == []


def test_overlong_commentary_is_rejected():
    long_text = " ".join(["Black should defend f7."] * 30)
    assert any("longer than" in p for p in check_narration(long_text, blunder()))
