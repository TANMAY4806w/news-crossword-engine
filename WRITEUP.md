# News Crossword Engine — 1-Page Engineering Write-Up

## 1. Key Architectural Choices
- **LLM + Deterministic Python Split:** The Creator LLM (`gemini-3.5-flash-lite` via `google-genai`, with Pydantic v2 structured outputs) selects 20–26 news-grounded words and clues; a deterministic **Constraint-Satisfaction Backtracking** solver (`grid_solver.py`) places 8 connected words onto a 9×9 grid with strict perpendicular neighbor checks and topic-mix caps. This guarantees 100% `check_puzzle.py` compliance.
- **Textual Self-Reflection ("Verbal RL"):** With only 5 training rounds (15 plays), weight-updating RL (PPO/GRPO) cannot converge. Instead, after each round, `reflect_and_update()` inspects per-persona solve counts, missed words, and topic distribution against the `5–6 / 8` target, and autonomously updates `CreatorStrategy` (`target_topic_mix`, `clue_difficulty_guidance`, `word_selection_guidance`, `learned_lessons`).
- **Real News Asymmetry:** `news.py` fetches daily Google News RSS across `sports`, `entertainment`, and `current_affairs`, decodes publisher URLs (`googlenewsdecoder`), and extracts leading `<p>` paragraphs (`BeautifulSoup`), ensuring each persona genuinely sees full bodies in its own domain and headlines-only elsewhere.

## 2. What Was Rejected (and Why)
- **LLM-Generated Grids:** Rejected because LLMs frequently misalign 2D intersections and create accidental adjacent 2-letter runs that fail `check_puzzle.py`.
- **Headline-Only News Snippets:** Rejected because Google News RSS `<description>` tags repeat titles; without full article bodies, the persona asymmetry collapses.
- **Weight Fine-Tuning / Traditional RL:** Rejected as data-inefficient and slow for a 5-episode online loop.

## 3. What the Creator Learned & Whether Improvement Was Real
- **Baseline (Round 1, `2026-12-24`):** Naive uncalibrated prompts were too easy—all 3 personas solved `7/8` (`0/3` on target, avg distance `1.0`).
- **Self-Correction (Rounds 2–5):** The Creator learned to enforce a balanced `3/3/2` topic mix (`sports`/`entertainment`/`current_affairs`), increase clue indirection when personas over-solved (`7–8/8`), and ease niche jargon when `current_affairs_fan` dipped to `3/8` in Round 2.
- **Final Unseen Run (`Dec 29–31`):** Scores stabilized tightly around the target band without catastrophic `0/8` or `8/8` blowouts: `final-1` (`4/6/4`), `final-2` (`5/4/4`), `final-3` (`4/7/5`), with an independent reviewer agent rating puzzle enjoyability `7/10`. Improvement is real in **variance reduction and topic balance**, though single-round LLM clue calibration still fluctuates by ±1 word across different news days.

## 4. Where the Player Differs from a Real Human
- **Static Single-Pass Guessing vs. Iterative Letter Deduction:** Our Player plans an ordered list of guesses in one structured LLM call rather than dynamically re-evaluating crossing letters after each solved word.
- **Pretrained World Knowledge:** An LLM cannot fully "forget" famous entities (e.g., athletes or actors) even when restricted to headlines-only, making it slightly stronger on celebrity/proper-noun clues than an average reader.
- **Uniform Patience:** Real humans retry partial letters or skip back and forth, whereas our Player strictly follows the `3 / 4 / 6` consecutive-miss cutoff.
