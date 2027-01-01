"""Creator (with self-improvement) and stateless 3-Persona Player agents."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from grid_solver import solve_grid
from llm import call_structured
from news import Topic

Persona = Literal["sports_fan", "entertainment_fan", "current_affairs_fan"]

PERSONA_CONFIG: dict[Persona, dict] = {
    "sports_fan": {
        "full_topic": "sports",
        "miss_limit": 3,
        "bio": "Avid sports fan who reads full sports articles (cricket, football, NBA, etc.) but only skims headlines for entertainment and current affairs.",
    },
    "entertainment_fan": {
        "full_topic": "entertainment",
        "miss_limit": 4,
        "bio": "Pop-culture & film fan who reads full entertainment articles (movies, music, celebrities) but only skims headlines for sports and current affairs.",
    },
    "current_affairs_fan": {
        "full_topic": "current_affairs",
        "miss_limit": 6,
        "bio": "News & tech follower who reads full politics/business/tech articles but only skims headlines for sports and entertainment.",
    },
}


# ---------- Pydantic Schemas ----------

class CandidateWord(BaseModel):
    answer: str = Field(description="Single uppercase A-Z word, 3 to 9 letters, no spaces.")
    clue: str = Field(description="Short fun crossword clue grounded in the article; MUST NOT contain the answer.")
    topic: Topic
    article_index: int = Field(description="0-based index of the article in that topic's list.")


class CandidateBatch(BaseModel):
    candidates: list[CandidateWord] = Field(min_length=12, max_length=24)


class TopicMix(BaseModel):
    sports: int = 3
    entertainment: int = 3
    current_affairs: int = 2


class CreatorStrategy(BaseModel):
    version: int = 1
    target_topic_mix: TopicMix = Field(default_factory=TopicMix)
    clue_difficulty_guidance: str = (
        "Write straightforward clues directly describing the news event."
    )
    word_selection_guidance: str = (
        "Pick single-word answers (3 to 9 uppercase letters) from the news articles."
    )
    learned_lessons: list[str] = Field(default_factory=list)


class ReflectionUpdate(BaseModel):
    diagnosis: str
    change_summary: str
    clue_difficulty_guidance: str
    word_selection_guidance: str
    target_topic_mix: TopicMix
    learned_lessons: list[str] = Field(max_length=6)


class PlayerGuessItem(BaseModel):
    word_id: str = Field(description="Clue ID such as 1A or 2D.")
    guess: str = Field(description="Single uppercase A-Z guess matching exact word length, or empty string '' if unsure.")


class PlayerAttemptPlan(BaseModel):
    attempts: list[PlayerGuessItem]


# ---------- Helper Formatting ----------

def _format_news_for_creator(digest: dict[str, list[dict]]) -> str:
    lines: list[str] = []
    for topic in ("sports", "entertainment", "current_affairs"):
        lines.append(f"=== TOPIC: {topic} ===")
        for idx, art in enumerate(digest.get(topic, [])):
            lines.append(f"[{topic} #{idx}] TITLE: {art['title']}")
            lines.append(f"BODY: {art['body'][:700]}")
    return "\n".join(lines)


def _format_news_for_persona(digest: dict[str, list[dict]], persona: Persona) -> str:
    full_topic = PERSONA_CONFIG[persona]["full_topic"]
    lines: list[str] = []
    for topic in ("sports", "entertainment", "current_affairs"):
        if topic == full_topic:
            lines.append(f"=== {topic.upper()} (FULL ARTICLES READ) ===")
            for art in digest.get(topic, []):
                lines.append(f"- {art['title']}\n  {art['body'][:900]}")
        else:
            lines.append(f"=== {topic.upper()} (HEADLINES ONLY) ===")
            for art in digest.get(topic, []):
                lines.append(f"- {art['title']}")
    return "\n".join(lines)


def _order_candidates_by_mix(candidates: list[dict], mix: TopicMix) -> list[dict]:
    """Interleave candidates to encourage the Creator's target topic distribution."""
    buckets: dict[str, list[dict]] = {"sports": [], "entertainment": [], "current_affairs": []}
    for c in candidates:
        buckets.setdefault(c["topic"], []).append(c)
    for b in buckets.values():
        b.sort(key=lambda x: -len(x["answer"]))

    ordered: list[dict] = []
    quotas = {
        "sports": max(1, mix.sports),
        "entertainment": max(1, mix.entertainment),
        "current_affairs": max(1, mix.current_affairs),
    }
    while any(buckets.values()):
        for topic in ("sports", "entertainment", "current_affairs"):
            take = quotas[topic]
            for _ in range(take):
                if buckets[topic]:
                    ordered.append(buckets[topic].pop(0))
    return ordered


# ---------- Creator Agent ----------

def create_puzzle(
    puzzle_id: str,
    news_date: str,
    digest: dict[str, list[dict]],
    strategy: CreatorStrategy,
) -> dict:
    """Generate a 9x9, 8-word connected puzzle using current CreatorStrategy."""
    system_prompt = (
        "You are an expert New York Times Mini-crossword Creator.\n"
        "Generate 20 to 26 candidate words (6-9 per topic: sports, entertainment, current_affairs) "
        "from today's news.\n"
        "Strict rules:\n"
        "- Each answer MUST be a single uppercase A-Z word, 3 to 9 letters (prefer 4 to 8).\n"
        "- Write crisp, fun, self-contained crossword clues (5 to 12 words) grounded in the news fact.\n"
        "- NEVER reference 'article', 'article 1', 'story #', or meta-labels in any clue.\n"
        "- Clues MUST NOT contain the answer.\n"
        "- Never invent URLs or dates; reference exact `topic` and `article_index`.\n"
        f"- Target topic mix for 8-word puzzle: {strategy.target_topic_mix.model_dump()}\n"
        f"- Word selection rule: {strategy.word_selection_guidance}\n"
        f"- Clue difficulty rule: {strategy.clue_difficulty_guidance}\n"
        + (
            "- Learned lessons from prior rounds:\n  * " + "\n  * ".join(strategy.learned_lessons)
            if strategy.learned_lessons
            else ""
        )
    )
    user_prompt = (
        f"News Date: {news_date}\n\n"
        f"{_format_news_for_creator(digest)}\n\n"
        "Return 18-24 high-quality candidate words with news-grounded clues."
    )

    for attempt in range(4):
        batch, _ = call_structured(system_prompt, user_prompt, CandidateBatch, temperature=0.4 + 0.15 * attempt)
        enriched: list[dict] = []
        for c in batch.candidates:
            articles = digest.get(c.topic, [])
            if not articles:
                continue
            art = articles[min(max(c.article_index, 0), len(articles) - 1)]
            ans = re.sub(r"[^A-Z]", "", c.answer.upper())
            if not (3 <= len(ans) <= 9):
                continue
            if ans.lower() in re.sub(r"[^a-z]", "", c.clue.lower()):
                continue
            if re.search(r"\barticle\s*#?\d*\b", c.clue, re.I):
                continue
            enriched.append(
                {
                    "answer": ans,
                    "clue": c.clue.strip(),
                    "topic": c.topic,
                    "source": {
                        "title": art["title"],
                        "url": art["url"],
                        "published_date": news_date,
                    },
                }
            )

        ordered = _order_candidates_by_mix(enriched, strategy.target_topic_mix)
        solved = solve_grid(ordered, topic_mix=strategy.target_topic_mix.model_dump())
        if solved is not None:
            grid_rows, numbered_words = solved
            return {
                "puzzle_id": puzzle_id,
                "news_date": news_date,
                "grid": grid_rows,
                "words": numbered_words,
                "plays": [],
            }

    raise RuntimeError(f"Could not place 8 connected words on 9x9 grid for {news_date}")


# ---------- Player Agent (Fixed, Stateless, Never Sees Answers) ----------

def _describe_crossings(words: list[dict]) -> list[str]:
    """Give player only blank lengths + intersection geometry (no answers)."""
    cell_map: dict[tuple[int, int], list[tuple[str, int]]] = {}
    for w in words:
        r0, c0 = w["row"] - 1, w["col"] - 1
        dr, dc = (0, 1) if w["direction"] == "across" else (1, 0)
        for i in range(len(w["answer"])):
            cell_map.setdefault((r0 + dr * i, c0 + dc * i), []).append((w["id"], i + 1))

    descriptions: list[str] = []
    for w in words:
        r0, c0 = w["row"] - 1, w["col"] - 1
        dr, dc = (0, 1) if w["direction"] == "across" else (1, 0)
        crosses: list[str] = []
        for i in range(len(w["answer"])):
            mates = [f"{mid}@{mpos}" for mid, mpos in cell_map[(r0 + dr * i, c0 + dc * i)] if mid != w["id"]]
            if mates:
                crosses.append(f"letter {i+1} crosses {', '.join(mates)}")
        cross_str = "; ".join(crosses) if crosses else "no crossings"
        descriptions.append(
            f"- {w['id']} ({w['direction']}, {len(w['answer'])} letters, {cross_str}): {w['clue']}"
        )
    return descriptions


def play_puzzle_as_persona(
    puzzle: dict,
    digest: dict[str, list[dict]],
    persona: Persona,
) -> dict:
    """Stateless fixed player solving `puzzle` as `persona`. Never sees answers."""
    cfg = PERSONA_CONFIG[persona]
    miss_limit: int = cfg["miss_limit"]
    words = puzzle["words"]
    word_by_id = {w["id"]: w for w in words}

    # Blank grid structure only ('_' for letter cell, '#' for blocked cell)
    blank_grid = "\n".join(re.sub(r"[A-Z]", "_", row) for row in puzzle["grid"])
    clue_lines = "\n".join(_describe_crossings(words))
    news_view = _format_news_for_persona(digest, persona)

    system_prompt = (
        f"You are playing a 9x9 news crossword as: {persona}.\n"
        f"Profile: {cfg['bio']}\n"
        f"Give-up rule: You give up if you miss {miss_limit} clues in a row.\n"
        "Rules:\n"
        "- Attempt clues in your preferred solving order (easiest/most confident first).\n"
        "- Only guess words you can genuinely infer from the clues, your news access, and general knowledge.\n"
        "- If you don't know a word, return empty string '' for guess (do NOT randomly hallucinate).\n"
        "- Every guess must be uppercase A-Z matching the exact clue length."
    )
    user_prompt = (
        f"BLANK 9x9 GRID:\n{blank_grid}\n\n"
        f"CLUES:\n{clue_lines}\n\n"
        f"YOUR NEWS ACCESS TODAY:\n{news_view}\n\n"
        "Return your ordered attempts for the 8 clues."
    )

    plan, _ = call_structured(system_prompt, user_prompt, PlayerAttemptPlan, temperature=0.2)

    # Simulate strict check_puzzle.py streak & stopping rules
    attempts: list[dict] = []
    seen_ids: set[str] = set()
    streak = 0
    solved: set[str] = set()

    ordered_items = list(plan.attempts)
    # Ensure any unmentioned clues are appended as empty misses if persona hasn't given up yet
    mentioned = {item.word_id for item in ordered_items}
    for w in words:
        if w["id"] not in mentioned:
            ordered_items.append(PlayerGuessItem(word_id=w["id"], guess=""))

    for item in ordered_items:
        if streak >= miss_limit:
            break
        wid = item.word_id
        if wid not in word_by_id or wid in seen_ids:
            continue
        seen_ids.add(wid)

        guess = re.sub(r"[^A-Z]", "", item.guess.upper())
        actual = word_by_id[wid]["answer"]
        if len(guess) != len(actual):
            guess = "" if not guess else guess

        attempts.append({"word": wid, "guess": guess})
        if guess == actual:
            solved.add(wid)
            streak = 0
        else:
            streak += 1

    return {
        "persona": persona,
        "attempts": attempts,
        "gave_up": streak >= miss_limit,
        "words_solved": len(solved),
    }


def play_all_personas(puzzle: dict, digest: dict[str, list[dict]]) -> dict:
    """Run all 3 personas on the same puzzle and attach plays."""
    plays = [
        play_puzzle_as_persona(puzzle, digest, persona)
        for persona in ("sports_fan", "entertainment_fan", "current_affairs_fan")
    ]
    puzzle["plays"] = plays
    return puzzle


# ---------- Creator Self-Improvement Step ----------

def reflect_and_update(
    round_num: int,
    puzzle: dict,
    strategy: CreatorStrategy,
) -> tuple[CreatorStrategy, dict]:
    """Creator inspects play logs and autonomously updates its strategy for the next round."""
    word_map = {w["id"]: w for w in puzzle["words"]}
    topic_counts: dict[str, int] = {"sports": 0, "entertainment": 0, "current_affairs": 0}
    for w in puzzle["words"]:
        topic_counts[w["topic"]] = topic_counts.get(w["topic"], 0) + 1

    play_summaries: list[str] = []
    scores: dict[str, int] = {}
    for p in puzzle["plays"]:
        who = p["persona"]
        scores[who] = p["words_solved"]
        solved_words = [
            f"{a['word']}({word_map[a['word']]['topic']}:{word_map[a['word']]['answer']})"
            for a in p["attempts"]
            if a["guess"] == word_map[a["word"]]["answer"]
        ]
        missed_words = [
            f"{a['word']}({word_map[a['word']]['topic']}:{word_map[a['word']]['answer']})"
            for a in p["attempts"]
            if a["guess"] != word_map[a["word"]]["answer"]
        ]
        status = "ON_TARGET (5-6)" if 5 <= p["words_solved"] <= 6 else ("TOO_HARD (<5)" if p["words_solved"] < 5 else "TOO_EASY (>6)")
        play_summaries.append(
            f"- {who}: solved {p['words_solved']}/8 [{status}], gave_up={p['gave_up']}\n"
            f"  Solved: {', '.join(solved_words) or 'none'}\n"
            f"  Missed: {', '.join(missed_words) or 'none'}"
        )

    system_prompt = (
        "You are the self-improvement optimizer for the Crossword Creator agent.\n"
        "Target: EVERY persona should solve 5 or 6 out of 8 words (<5 is too hard, >6 is too easy).\n"
        "Make measured, incremental adjustments—avoid overcorrecting wildly between rounds.\n"
        "Keep topic mix balanced (close to 3 sports, 3 entertainment, 2 current_affairs) so no persona "
        "gets 0/8 or 8/8, and tune clue specificity so each persona solves its own domain + 2-3 headline/crossing clues."
    )
    user_prompt = (
        f"ROUND {round_num} TELEMETRY (news_date={puzzle['news_date']}):\n"
        f"Puzzle topic mix used: {topic_counts}\n"
        f"Current Strategy v{strategy.version}:\n{strategy.model_dump_json(indent=2)}\n\n"
        f"PERSONA RESULTS:\n" + "\n".join(play_summaries) + "\n\n"
        "Return an improved CreatorStrategy update."
    )

    upd, _ = call_structured(system_prompt, user_prompt, ReflectionUpdate, temperature=0.3)
    new_strategy = CreatorStrategy(
        version=strategy.version + 1,
        target_topic_mix=upd.target_topic_mix,
        clue_difficulty_guidance=upd.clue_difficulty_guidance,
        word_selection_guidance=upd.word_selection_guidance,
        learned_lessons=upd.learned_lessons,
    )
    on_target = sum(1 for v in scores.values() if 5 <= v <= 6)
    avg_distance = round(sum(min(abs(v - 5), abs(v - 6)) for v in scores.values()) / 3.0, 2)
    log_entry = {
        "round": round_num,
        "news_date": puzzle["news_date"],
        "topic_mix": topic_counts,
        "scores": scores,
        "personas_on_target": f"{on_target}/3",
        "avg_distance_from_5_6": avg_distance,
        "diagnosis": upd.diagnosis,
        "change_summary": upd.change_summary,
        "strategy_version": new_strategy.version,
    }
    return new_strategy, log_entry
