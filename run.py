"""Single-command runner: 5 self-improvement rounds + 3 unseen final puzzles."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

from agents import CreatorStrategy, create_puzzle, play_all_personas, reflect_and_update
from check_puzzle import check
from news import get_news_for_date


def build_date_schedule() -> tuple[list[str], list[str]]:
    """Return 5 training dates followed by 3 unseen final dates (ending yesterday)."""
    yesterday = date.today() - timedelta(days=1)
    # 8 consecutive days ending yesterday: first 5 = training, last 3 = unseen final
    all_days = [(yesterday - timedelta(days=i)).isoformat() for i in range(7, -1, -1)]
    return all_days[:5], all_days[5:]


def main() -> None:
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_dates, final_dates = build_date_schedule()
    print(f"Training dates (5 rounds): {train_dates}")
    print(f"Final unseen dates (3):    {final_dates}\n")

    strategy = CreatorStrategy()
    improvement_log: list[dict] = []

    # --- Phase 1: 5 Autonomous Self-Improvement Rounds ---
    for idx, news_date in enumerate(train_dates, start=1):
        print(f"[Round {idx}/5] Fetching news for {news_date}...")
        digest = get_news_for_date(news_date)
        puzzle = create_puzzle(f"train-{idx}", news_date, digest, strategy)
        puzzle = play_all_personas(puzzle, digest)

        errs = check(puzzle)
        if errs:
            raise RuntimeError(f"train-{idx} failed check_puzzle: {errs}")

        (out_dir / f"train_round_{idx}.json").write_text(
            json.dumps(puzzle, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        strategy, log_entry = reflect_and_update(idx, puzzle, strategy)
        improvement_log.append(log_entry)
        print(
            f"  Scores: {log_entry['scores']} | On Target: {log_entry['personas_on_target']} "
            f"| Avg Dist: {log_entry['avg_distance_from_5_6']}"
        )
        print(f"  Creator Change -> {log_entry['change_summary']}\n")

    (out_dir / "improvement_log.json").write_text(
        json.dumps(improvement_log, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "final_strategy.json").write_text(
        strategy.model_dump_json(indent=2), encoding="utf-8"
    )

    # --- Phase 2: Final Run on 3 Unseen Days (Frozen Final Creator) ---
    print("=== Running Final Frozen Creator on 3 Unseen Days ===")
    all_passed = True
    for idx, news_date in enumerate(final_dates, start=1):
        pid = f"final-{idx}"
        print(f"[{pid}] Generating & playing for {news_date}...")
        digest = get_news_for_date(news_date)
        puzzle = create_puzzle(pid, news_date, digest, strategy)
        puzzle = play_all_personas(puzzle, digest)

        out_path = out_dir / f"{pid}.json"
        out_path.write_text(json.dumps(puzzle, indent=2, ensure_ascii=False), encoding="utf-8")

        errs = check(puzzle)
        status = "PASS" if not errs else f"FAIL: {errs}"
        if errs:
            all_passed = False
        scores = {p["persona"]: p["words_solved"] for p in puzzle["plays"]}
        print(f"  {out_path} -> {status} | Scores: {scores}")

    if not all_passed:
        raise SystemExit(1)
    print("\nAll 3 final puzzles passed check_puzzle.py!")


if __name__ == "__main__":
    main()
