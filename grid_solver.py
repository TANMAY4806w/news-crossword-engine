"""Deterministic 9x9 connected 8-word crossword grid solver."""

from __future__ import annotations

import re
import time

SIZE = 9
TARGET_WORDS = 8


def _can_place(
    grid: list[list[str]],
    word: str,
    r: int,
    c: int,
    direction: str,
    require_intersection: bool,
) -> tuple[bool, int]:
    """Check strict crossword placement rules (no accidental adjacent runs)."""
    n = len(word)
    dr, dc = (0, 1) if direction == "across" else (1, 0)
    pr, pc = (1, 0) if direction == "across" else (0, 1)  # perpendicular axis

    end_r = r + dr * (n - 1)
    end_c = c + dc * (n - 1)
    if not (0 <= r < SIZE and 0 <= c < SIZE and 0 <= end_r < SIZE and 0 <= end_c < SIZE):
        return False, 0

    # End-caps must be empty or out-of-bounds
    br, bc = r - dr, c - dc
    ar, ac = end_r + dr, end_c + dc
    if 0 <= br < SIZE and 0 <= bc < SIZE and grid[br][bc] != "#":
        return False, 0
    if 0 <= ar < SIZE and 0 <= ac < SIZE and grid[ar][ac] != "#":
        return False, 0

    intersections = 0
    for i, ch in enumerate(word):
        cr, cc = r + dr * i, c + dc * i
        cell = grid[cr][cc]
        if cell != "#":
            if cell != ch:
                return False, 0
            intersections += 1
        else:
            # Empty cell cannot touch perpendicular neighbors (prevents accidental 2+ letter runs)
            for s in (-1, 1):
                nr, nc = cr + pr * s, cc + pc * s
                if 0 <= nr < SIZE and 0 <= nc < SIZE and grid[nr][nc] != "#":
                    return False, 0

    if require_intersection and intersections == 0:
        return False, 0
    return True, intersections


def _place(
    grid: list[list[str]], word: str, r: int, c: int, direction: str
) -> list[tuple[int, int, str]]:
    dr, dc = (0, 1) if direction == "across" else (1, 0)
    changes: list[tuple[int, int, str]] = []
    for i, ch in enumerate(word):
        cr, cc = r + dr * i, c + dc * i
        if grid[cr][cc] == "#":
            changes.append((cr, cc, "#"))
            grid[cr][cc] = ch
    return changes


def _unplace(grid: list[list[str]], changes: list[tuple[int, int, str]]) -> None:
    for cr, cc, prev in changes:
        grid[cr][cc] = prev


def _number_grid(
    grid_rows: list[str],
    placed_lookup: dict[tuple[str, int, int, str], dict],
) -> list[dict]:
    """Assign standard 1A/1D/... IDs matching check_puzzle.py numbering."""
    at = lambda r, c: grid_rows[r][c] if 0 <= r < SIZE and 0 <= c < SIZE else "#"
    numbered: list[dict] = []
    n = 0
    for r in range(SIZE):
        for c in range(SIZE):
            if at(r, c) == "#":
                continue
            starts: list[tuple[str, str]] = []
            for d, dr, dc in (("across", 0, 1), ("down", 1, 0)):
                if at(r - dr, c - dc) == "#" and at(r + dr, c + dc) != "#":
                    w, y, x = "", r, c
                    while at(y, x) != "#":
                        w += at(y, x)
                        y += dr
                        x += dc
                    starts.append((d, w))
            if starts:
                n += 1
                for d, w in starts:
                    meta = placed_lookup[(d, r + 1, c + 1, w)]
                    numbered.append(
                        {
                            "id": f"{n}{d[0].upper()}",
                            "direction": d,
                            "row": r + 1,
                            "col": c + 1,
                            "answer": w,
                            "clue": meta["clue"],
                            "topic": meta["topic"],
                            "source": meta["source"],
                        }
                    )
    return numbered


def _solve_once(
    clean: list[dict],
    time_limit_s: float,
    topic_caps: dict[str, int] | None = None,
) -> tuple[list[str], list[dict]] | None:
    grid = [["#"] * SIZE for _ in range(SIZE)]
    placed: list[tuple[str, int, int, dict]] = []
    used_indices: set[int] = set()
    topic_counts: dict[str, int] = {}
    deadline = time.monotonic() + time_limit_s

    def backtrack() -> bool:
        if len(placed) == TARGET_WORDS:
            return True
        if time.monotonic() > deadline:
            return False

        is_first = len(placed) == 0
        for idx, cand in enumerate(clean):
            if idx in used_indices:
                continue
            t = cand.get("topic", "other")
            if topic_caps and topic_counts.get(t, 0) >= topic_caps.get(t, TARGET_WORDS):
                continue
            word = cand["answer"]
            placements: list[tuple[int, int, int, str]] = []
            if is_first:
                for d in ("across", "down"):
                    for r in (2, 3, 4, 1, 5, 0):
                        for c in (1, 2, 0, 3, 4):
                            ok, _ = _can_place(grid, word, r, c, d, require_intersection=False)
                            if ok:
                                placements.append((0, r, c, d))
            else:
                for d in ("across", "down"):
                    for r in range(SIZE):
                        for c in range(SIZE):
                            ok, hits = _can_place(grid, word, r, c, d, require_intersection=True)
                            if ok:
                                placements.append((-hits, r, c, d))
                placements.sort()

            for _, r, c, d in placements[:10]:
                changes = _place(grid, word, r, c, d)
                placed.append((d, r + 1, c + 1, cand))
                used_indices.add(idx)
                topic_counts[t] = topic_counts.get(t, 0) + 1
                if backtrack():
                    return True
                topic_counts[t] -= 1
                used_indices.remove(idx)
                placed.pop()
                _unplace(grid, changes)
        return False

    if not backtrack():
        return None

    grid_rows = ["".join(row) for row in grid]
    lookup = {(d, r, c, meta["answer"]): meta for d, r, c, meta in placed}
    numbered = _number_grid(grid_rows, lookup)
    return grid_rows, numbered


def solve_grid(
    candidates: list[dict],
    time_limit_s: float = 8.0,
    topic_mix: dict[str, int] | None = None,
) -> tuple[list[str], list[dict]] | None:
    """Place 8 connected words from `candidates` onto a 9x9 grid using multi-start backtracking."""
    import random

    clean: list[dict] = []
    seen_ans: set[str] = set()
    for item in candidates:
        ans = re.sub(r"[^A-Z]", "", str(item.get("answer", "")).upper())
        if not (3 <= len(ans) <= SIZE) or ans in seen_ans:
            continue
        clue = str(item.get("clue", "")).strip()
        if ans.lower() in re.sub(r"[^a-z]", "", clue.lower()):
            continue
        seen_ans.add(ans)
        clean.append({**item, "answer": ans, "clue": clue})

    if len(clean) < TARGET_WORDS:
        return None

    rng = random.Random(42)
    order1 = sorted(clean, key=lambda x: (abs(len(x["answer"]) - 6), -len(x["answer"])))
    attempts = [order1]
    for _ in range(3):
        shuffled = list(clean)
        rng.shuffle(shuffled)
        attempts.append(shuffled)

    cap_stages: list[dict[str, int] | None] = [None]
    if topic_mix:
        relaxed = {k: v + 1 for k, v in topic_mix.items()}
        cap_stages = [topic_mix, relaxed, None]

    per_try = max(0.35, time_limit_s / (len(attempts) * len(cap_stages)))
    for caps in cap_stages:
        for order in attempts:
            res = _solve_once(order, per_try, topic_caps=caps)
            if res is not None:
                return res
    return None


if __name__ == "__main__":
    sample_words = [
        {"answer": "TRAILER", "clue": "Two-minute preview", "topic": "entertainment", "source": {"title": "t", "url": "https://example.com", "published_date": "2026-12-30"}},
        {"answer": "WICKET", "clue": "Cricket dismissal", "topic": "sports", "source": {"title": "t", "url": "https://example.com", "published_date": "2026-12-30"}},
        {"answer": "ALBUM", "clue": "Music collection", "topic": "entertainment", "source": {"title": "t", "url": "https://example.com", "published_date": "2026-12-30"}},
        {"answer": "BUDGET", "clue": "Annual spending plan", "topic": "current_affairs", "source": {"title": "t", "url": "https://example.com", "published_date": "2026-12-30"}},
        {"answer": "MEDAL", "clue": "Olympic prize", "topic": "sports", "source": {"title": "t", "url": "https://example.com", "published_date": "2026-12-30"}},
        {"answer": "MERGER", "clue": "Company combination", "topic": "current_affairs", "source": {"title": "t", "url": "https://example.com", "published_date": "2026-12-30"}},
        {"answer": "ACTOR", "clue": "Stage performer", "topic": "entertainment", "source": {"title": "t", "url": "https://example.com", "published_date": "2026-12-30"}},
        {"answer": "SINGER", "clue": "Vocal artist", "topic": "entertainment", "source": {"title": "t", "url": "https://example.com", "published_date": "2026-12-30"}},
        {"answer": "SUMMIT", "clue": "Global leaders meeting", "topic": "current_affairs", "source": {"title": "t", "url": "https://example.com", "published_date": "2026-12-30"}},
        {"answer": "STRIKER", "clue": "Football forward", "topic": "sports", "source": {"title": "t", "url": "https://example.com", "published_date": "2026-12-30"}},
    ]
    res = solve_grid(sample_words)
    assert res is not None, "Failed to solve sample grid"
    g, w = res
    print("\n".join(g))
    print("Placed:", [(x["id"], x["answer"]) for x in w])
