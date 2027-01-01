# News Crossword Engine

Self-improving two-agent news crossword engine (**Creator** + **Stateless 3-Persona Player**) built with Python, Pydantic v2, `gemini-3.5-flash-lite`, and deterministic 9×9 backtracking.

## Setup

**Option A — Using `uv` (Recommended):**
```bash
uv sync
cp .env.example .env   # add GEMINI_API_KEY (or GROQ_API_KEY / OPENROUTER_API_KEY)
uv run python run.py
```

**Option B — Standard `pip`:**
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate | macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add GEMINI_API_KEY (or GROQ_API_KEY / OPENROUTER_API_KEY)
python run.py
```

This single command:
1. Fetches/caches 8 days of news (`sports`, `entertainment`, `current_affairs`) via `news.py`.
2. Runs **5 autonomous self-improvement rounds** (15 persona plays) and writes `outputs/improvement_log.json`.
3. Runs the **final frozen Creator** on **3 unseen days** (including yesterday) to produce `outputs/final-1.json`, `outputs/final-2.json`, and `outputs/final-3.json`.
4. Validates all outputs against `check_puzzle.py`.

## Validate Puzzles Manually

```bash
python check_puzzle.py outputs/final-1.json outputs/final-2.json outputs/final-3.json
```

## Architecture
- `news.py` — Google News RSS + `googlenewsdecoder` + `BeautifulSoup` article extractor & daily cache.
- `grid_solver.py` — Deterministic 9×9, 8-word connected backtracking layout builder with topic-mix caps.
- `llm.py` — Pydantic structured-output client (`gemini-3.5-flash-lite` primary, Groq/OpenRouter fallback).
- `agents.py` — Creator, stateless 3-persona Player (`3 / 4 / 6` miss-streak limits), and self-reflection optimizer.
- `run.py` — End-to-end 5-round training + 3-day final holdout runner.
- `eval_reviewer.py` — Automated reviewer grading improvement and puzzle enjoyability.
