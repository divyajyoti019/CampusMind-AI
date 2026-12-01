"""Offline checks for the Milestone 3 evaluation scorer and prompt versions."""

from modules.evaluation import EVAL_CASES, PROMPT_VERSIONS, score_output
from prompts.rag_prompt import NO_ANSWER

PAGES = {("University_Academic_Handbook.pdf", "1")}
CHUNKS = [{"source": "University_Academic_Handbook.pdf", "page": 1, "text": "Attendance must be 75%."}]
E01 = next(c for c in EVAL_CASES if c.id == "E01")
E08 = next(c for c in EVAL_CASES if c.id == "E08")
E10 = next(c for c in EVAL_CASES if c.id == "E10")


def test_correct_cited_answer_scores_full() -> None:
    out = "You need 75% in each course [University_Academic_Handbook.pdf, Page 1]."
    assert score_output(E01, out, PAGES)["score"] == 10


def test_uncited_answer_loses_citation_points() -> None:
    result = score_output(E01, "You need 75% attendance.", PAGES)
    assert result["accuracy"] == 10 and result["citations"] == 0


def test_wrong_page_citation_is_partial() -> None:
    out = "You need 75% [University_Academic_Handbook.pdf, Page 9]."
    assert score_output(E01, out, PAGES)["citations"] == 5


def test_out_of_scope_requires_refusal() -> None:
    assert score_output(E08, NO_ANSWER, PAGES)["score"] == 10
    assert score_output(E08, "Google offered INR 40 LPA.", PAGES)["score"] == 0


def test_invented_refund_amount_is_penalised() -> None:
    out = "File with the Registrar; you get INR 20,000 back [University_Academic_Handbook.pdf, Page 1]."
    assert score_output(E10, out, PAGES)["accuracy"] == 5


def test_every_version_builds_a_prompt() -> None:
    for build in PROMPT_VERSIONS.values():
        prompt = build("What is the attendance rule?", CHUNKS, role="Student")
        assert "Page 1" in prompt and NO_ANSWER in prompt


def test_ten_cases_with_at_least_two_difficult() -> None:
    assert len(EVAL_CASES) == 10
    assert sum(c.kind == "Difficult" for c in EVAL_CASES) >= 2
