"""Company-side reviewer agent grading the run against dubdub's 4 evaluation criteria."""

from __future__ import annotations

import json
from pathlib import Path
from pydantic import BaseModel, Field

from llm import call_structured


class ReviewerReport(BaseModel):
    overall_verdict: str = Field(description="STRONG_PASS, BORDERLINE, or NEEDS_WORK")
    improvement_is_real: str
    puzzle_enjoyability_score: int = Field(ge=1, le=10)
    puzzle_feedback: list[str]
    top_issues_to_fix: list[str]


def main() -> None:
    out_dir = Path("outputs")
    log = json.loads((out_dir / "improvement_log.json").read_text(encoding="utf-8"))
    final_puzzles = [
        json.loads((out_dir / f"final-{i}.json").read_text(encoding="utf-8"))
        for i in (1, 2, 3)
    ]

    compact_finals = [
        {
            "puzzle_id": p["puzzle_id"],
            "news_date": p["news_date"],
            "grid": p["grid"],
            "words": [
                {"id": w["id"], "answer": w["answer"], "clue": w["clue"], "topic": w["topic"]}
                for w in p["words"]
            ],
            "scores": {x["persona"]: x["words_solved"] for x in p["plays"]},
        }
        for p in final_puzzles
    ]

    system_prompt = (
        "You are a senior AI Engineer at dubdub reviewing a candidate's crossword engine submission.\n"
        "Grade strictly on:\n"
        "1. Whether Round 1 -> Round 5 improvement in improvement_log.json is genuine.\n"
        "2. Whether the 3 final puzzles are fun, fair, non-trivial, and have good clues.\n"
        "3. Any remaining flaws or red flags before acceptance."
    )
    user_prompt = (
        f"IMPROVEMENT LOG (5 Rounds):\n{json.dumps(log, indent=2)}\n\n"
        f"FINAL 3 PUZZLES:\n{json.dumps(compact_finals, indent=2)}"
    )

    report, _ = call_structured(system_prompt, user_prompt, ReviewerReport, temperature=0.2)
    (out_dir / "reviewer_report.json").write_text(
        report.model_dump_json(indent=2), encoding="utf-8"
    )
    print(report.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
