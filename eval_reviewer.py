"""Strict dubdub Hiring Lead evaluator grading the full submission against 5,000-applicant competition."""

from __future__ import annotations

import json
from pathlib import Path
from pydantic import BaseModel, Field

from llm import call_structured


class StrictHiringEvaluation(BaseModel):
    shortlist_verdict: str = Field(description="STRONG_SHORTLIST, MAYBE_SHORTLIST, or REJECT")
    estimated_selection_odds_pct: int = Field(ge=0, le=100)
    score_creator_and_self_improvement: int = Field(ge=1, le=10)
    score_tools_models_algorithms: int = Field(ge=1, le=10)
    score_improvement_is_real: int = Field(ge=1, le=10)
    score_puzzle_enjoyability: int = Field(ge=1, le=10)
    what_beats_95_percent_of_applicants: list[str]
    brutal_weaknesses_vs_top_1_percent: list[str]
    high_roi_upgrades_before_sending: list[str]


def main() -> None:
    out_dir = Path("outputs")
    writeup = Path("WRITEUP.md").read_text(encoding="utf-8")
    readme = Path("README.md").read_text(encoding="utf-8")
    log = json.loads((out_dir / "improvement_log.json").read_text(encoding="utf-8"))
    final_strategy = json.loads((out_dir / "final_strategy.json").read_text(encoding="utf-8"))
    finals = [
        json.loads((out_dir / f"final-{i}.json").read_text(encoding="utf-8"))
        for i in (1, 2, 3)
    ]

    compact_finals = [
        {
            "puzzle_id": p["puzzle_id"],
            "news_date": p["news_date"],
            "grid": p["grid"],
            "words": [
                {
                    "id": w["id"],
                    "answer": w["answer"],
                    "clue": w["clue"],
                    "topic": w["topic"],
                    "source_title": w["source"]["title"],
                }
                for w in p["words"]
            ],
            "plays": [
                {
                    "persona": x["persona"],
                    "words_solved": x["words_solved"],
                    "gave_up": x["gave_up"],
                }
                for x in p["plays"]
            ],
        }
        for p in finals
    ]

    system_prompt = (
        "You are Supan, Hiring Lead for AI Engineer (Intern - Content Engine) at dubdub.\n"
        "You filtered 5,000 applicants down to this assignment stage and are now picking the top few to interview.\n"
        "Be brutally honest, skeptical, and realistic—do NOT flatter.\n"
        "Evaluate strictly on dubdub's 4 criteria:\n"
        "1. How the creator works and improves itself (without human intervention between rounds).\n"
        "2. Tools, models, and algorithms chosen, and why.\n"
        "3. Whether the improvement across Rounds 1-5 is genuinely real (not flat, not faked, and carries over to final-1..3).\n"
        "4. Whether humans would actually enjoy playing final-1..3 (clue wit, fairness, grid quality, zero glitches).\n"
        "Compare this submission against top 1% AI-engineer intern candidates."
    )

    user_prompt = (
        f"ARCHITECTURE SUMMARY:\n"
        "- news.py: Google News RSS + googlenewsdecoder + BeautifulSoup <p> extraction (real full bodies vs headlines-only).\n"
        "- grid_solver.py: Deterministic 9x9 CSP backtracking with topic-mix caps and perpendicular neighbor checks.\n"
        "- agents.py: Creator (gemini-3.5-flash-lite + Pydantic v2), stateless 3-persona Player (miss limits 3/4/6), and Textual Self-Reflection.\n"
        "- run.py: Single CLI command running 5 training rounds (Dec 24-28) + 3 unseen final days (Dec 29-31) + check_puzzle.py.\n\n"
        f"README.md:\n{readme}\n\n"
        f"WRITEUP.md:\n{writeup}\n\n"
        f"IMPROVEMENT LOG (5 Rounds):\n{json.dumps(log, indent=2)}\n\n"
        f"FINAL LEARNED STRATEGY:\n{json.dumps(final_strategy, indent=2)}\n\n"
        f"FINAL 3 PUZZLES:\n{json.dumps(compact_finals, indent=2)}"
    )

    report, _ = call_structured(system_prompt, user_prompt, StrictHiringEvaluation, temperature=0.2)
    (out_dir / "strict_hiring_eval.json").write_text(
        report.model_dump_json(indent=2), encoding="utf-8"
    )
    print(report.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
