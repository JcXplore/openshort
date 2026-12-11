"""Learn from the channel's YouTube Shorts analytics and steer the clip picker.

Self-host only. Once a day this module:
- reads the channel's recent Shorts through the YouTube Data and Analytics
  APIs (refresh token in ``YT_REFRESH_TOKEN``, created once by
  ``tools/yt_auth.py``);
- asks the LLM which patterns separate the winners from the flops;
- when views stall, starts one experiment from ``EXPERIMENTS``, and later
  keeps it or drops it depending on how the clips made under it did.

``main.get_viral_clips`` appends ``prompt_block()`` to the detail prompt and
tags every clip with ``active_experiment()``. ``app.post_to_socials`` records
each YouTube post with ``record_post`` so a short can be traced back to its
clip after the job directory is purged.

State lives in ``output/.performance/``. Dot entries of the output dir are
skipped by every sweep and ``/videos`` serves no ``.json``. Secrets stay in
the env.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import statistics
import time
from datetime import datetime, timedelta, timezone
from typing import List, Optional

PERF_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", ".performance")

RUN_EVERY_SECONDS = 24 * 3600
LOOKBACK_DAYS = 60
# A Short gets nearly all its views in its first 1-2 days, so once it is this
# old its total views are its score. Views per day would punish it for its age.
MATURE_DAYS = 3
SHORT_MAX_SECONDS = 180
EXPERIMENT_POSTS = 5       # matured posts an experiment needs before its verdict
EXPERIMENT_GIVE_UP_DAYS = 30
MAX_RULES = 8

# Tried in order on a stall, one at a time, each at most once.
EXPERIMENTS = [
    "Story-loop hooks: open the hook on an unresolved situation the clip resolves "
    "(\"This one call almost ended the stream\").",
    "Payoff first: start the clip on the reaction or result, then show how it happened.",
    "Shorter clips: aim for the low end of the allowed length and cut setup to the bare minimum.",
    "Number or fact-shock hooks and titles: lead with the most surprising number or claim in the clip.",
    "Question titles: write the YouTube title as a direct question the clip answers.",
    "Longer clips: use the upper end of the allowed length so the whole story lands.",
]


def _path(name: str) -> str:
    return os.path.join(PERF_DIR, name)


def configured() -> bool:
    return all(os.environ.get(k) for k in ("YT_CLIENT_ID", "YT_CLIENT_SECRET", "YT_REFRESH_TOKEN"))


# --- state files ------------------------------------------------------------

def record_post(entry: dict) -> None:
    """Append one post to posts.jsonl. Never raises: a post must not fail on this."""
    try:
        os.makedirs(PERF_DIR, exist_ok=True)
        with open(_path("posts.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception as e:
        print(f"⚠️ yt_performance: could not record post: {e}")


def load_posts() -> List[dict]:
    try:
        with open(_path("posts.jsonl"), encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    except (OSError, ValueError):
        return []


def load_learnings() -> dict:
    try:
        with open(_path("learnings.json"), encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_learnings(data: dict) -> None:
    os.makedirs(PERF_DIR, exist_ok=True)
    tmp = _path("learnings.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, _path("learnings.json"))


def active_experiment(learnings: Optional[dict] = None) -> Optional[str]:
    exp = (learnings if learnings is not None else load_learnings()).get("experiment")
    return exp.get("name") if isinstance(exp, dict) else None


def prompt_block(learnings: Optional[dict] = None) -> str:
    """Text appended to the detail prompt; "" when nothing has been learned yet."""
    data = learnings if learnings is not None else load_learnings()
    # Read back from a file: text only, capped, never trusted as structure.
    rules = [str(r)[:200] for r in (data.get("rules") or []) + (data.get("kept") or [])
             if str(r).strip()][:MAX_RULES + len(EXPERIMENTS)]
    exp = active_experiment(data)
    if not rules and not exp:
        return ""
    # Worded as requirements: as soft advice the model applied them to 1 clip in 6.
    lines = ["", "WHAT WORKS ON THIS CHANNEL (learned from its own Shorts analytics)."
             " These are REQUIREMENTS: apply every rule to every clip, its moment, hook and"
             " `video_title_for_youtube_short`. Only the clip length band above overrides them:"]
    lines += [f"- {r}" for r in rules]
    if exp:
        lines.append(f"THIS WEEK'S EXPERIMENT (apply it to every clip): {exp[:300]}")
    return "\n".join(lines) + "\n"


# --- pure analysis ----------------------------------------------------------

def parse_iso_duration(value: str) -> float:
    m = re.fullmatch(r"P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", value or "")
    if not m:
        return 0.0
    d, h, mi, s = (int(x or 0) for x in m.groups())
    return float(d * 86400 + h * 3600 + mi * 60 + s)


def _dt(value: str) -> datetime:
    return datetime.fromisoformat(str(value).replace("Z", "+00:00"))


def matured(shorts: List[dict], now: datetime) -> List[dict]:
    """Shorts old enough to judge, oldest first, each carrying ``score`` (total views)."""
    cutoff = now - timedelta(days=MATURE_DAYS)
    out = [dict(s, score=float(s.get("views") or 0)) for s in shorts if _dt(s["published_at"]) <= cutoff]
    return sorted(out, key=lambda s: s["published_at"])


def is_stalled(mature: List[dict]) -> bool:
    """Median views of the last 5 below the median of the 10 before them."""
    if len(mature) < 15:
        return False
    recent = [s["score"] for s in mature[-5:]]
    before = [s["score"] for s in mature[-15:-5]]
    return statistics.median(recent) < statistics.median(before)


def _norm_title(t: str) -> str:
    return " ".join(str(t or "").split()).casefold()[:100]


def match_posts(shorts: List[dict], posts: List[dict]) -> List[dict]:
    """Attach each post (clip metadata) to the short YouTube published from it.

    shortcut: exact title match published after the post was sent; upgrade to
    Upload-Post's post_url if titles get edited in YouTube Studio after posting.
    """
    taken = set()
    out = [dict(s) for s in shorts]
    for post in sorted(posts, key=lambda p: p.get("posted_at") or ""):
        title = _norm_title(post.get("title"))
        if not title:
            continue
        try:
            sent = _dt(post["posted_at"]) - timedelta(days=1)
        except (KeyError, ValueError):
            continue
        candidates = [s for s in out if s["id"] not in taken
                      and _norm_title(s.get("title")) == title and _dt(s["published_at"]) >= sent]
        if candidates:
            best = min(candidates, key=lambda s: s["published_at"])
            best["post"] = post
            taken.add(best["id"])
    return out


def winners_and_flops(mature: List[dict]):
    """Top and bottom fifth by views/day (at least one each once there are 5)."""
    if len(mature) < 5:
        return [], []
    ranked = sorted(mature, key=lambda s: s["score"], reverse=True)
    k = max(1, len(ranked) // 5)
    return ranked[:k], ranked[-k:]


def step_experiment(learnings: dict, mature: List[dict], now: datetime) -> dict:
    """Start, keep or drop the experiment. Returns the updated learnings."""
    data = dict(learnings)
    history = list(data.get("experiment_history") or [])
    kept = list(data.get("kept") or [])
    exp = data.get("experiment")
    if isinstance(exp, dict):
        tagged = [s for s in mature if (s.get("post") or {}).get("experiment") == exp["name"]]
        if len(tagged) >= EXPERIMENT_POSTS:
            median = statistics.median(s["score"] for s in tagged)
            won = median > float(exp.get("baseline") or 0)
            history.append({"name": exp["name"], "result": "kept" if won else "dropped",
                            "median_views": round(median, 1), "baseline_views": exp.get("baseline"),
                            "ended_at": now.isoformat()})
            if won:
                kept.append(exp["name"])
            exp = None
        elif now - _dt(exp["started_at"]) > timedelta(days=EXPERIMENT_GIVE_UP_DAYS):
            history.append({"name": exp["name"], "result": "inconclusive",
                            "ended_at": now.isoformat()})
            exp = None
    if exp is None and is_stalled(mature):
        tried = {h.get("name") for h in history}
        nxt = next((e for e in EXPERIMENTS if e not in tried), None)
        if nxt:
            baseline = statistics.median(s["score"] for s in mature[-15:])
            exp = {"name": nxt, "started_at": now.isoformat(), "baseline": round(baseline, 1)}
    data.update(experiment=exp, experiment_history=history, kept=kept)
    return data


def learner_prompt(winners: List[dict], flops: List[dict]) -> str:
    def per_k(n, views):
        return round(1000 * n / views, 1) if views and n is not None else None

    def row(s):
        post = s.get("post") or {}
        views = s.get("views") or 0
        return {"title": s.get("title"), "hook": post.get("hook"), "why_picked": post.get("why"),
                "length_s": round(s.get("duration") or 0), "views": views,
                # engagedViews/views: the closest API number to Studio's "stayed vs swiped away"
                "stayed_pct": round(100 * s["engaged"] / views, 1) if views and s.get("engaged") is not None else None,
                "avg_view_pct": s.get("avg_view_pct"),
                "likes_per_1k": per_k(s.get("likes"), views), "subs_per_1k": per_k(s.get("subs_gained"), views)}
    return (
        "You coach a YouTube Shorts channel. Below are its best and worst recent Shorts.\n"
        f"Write at most {MAX_RULES} short, concrete rules (one sentence each, in English) "
        "for choosing future clips and writing their hook and title: what the winners do "
        "that the flops don't (hook pattern, title style, length, type of moment, "
        "how fast it gets to the point). `stayed_pct` is the share of viewers who did not "
        "swipe away, so it judges the first seconds; `avg_view_pct` judges the rest. "
        "A Short with very few views never left YouTube's first test audience: its opening "
        "lost them. Only rules the data supports; no generic advice; "
        "no view counts in the rules.\n"
        f"WINNERS: {json.dumps([row(s) for s in winners], ensure_ascii=False)}\n"
        f"FLOPS: {json.dumps([row(s) for s in flops], ensure_ascii=False)}\n"
        'Return only {"rules": ["..."]}'
    )


# --- network ----------------------------------------------------------------

async def _access_token(client) -> str:
    r = await client.post("https://oauth2.googleapis.com/token", data={
        "client_id": os.environ["YT_CLIENT_ID"],
        "client_secret": os.environ["YT_CLIENT_SECRET"],
        "refresh_token": os.environ["YT_REFRESH_TOKEN"],
        "grant_type": "refresh_token",
    })
    r.raise_for_status()
    return r.json()["access_token"]


async def fetch_shorts(client, token: str, now: datetime) -> List[dict]:
    headers = {"Authorization": f"Bearer {token}"}
    api = "https://www.googleapis.com/youtube/v3"

    async def get(path, **params):
        r = await client.get(f"{api}/{path}", params=params, headers=headers)
        r.raise_for_status()
        return r.json()

    ch = await get("channels", part="contentDetails", mine="true")
    uploads = ch["items"][0]["contentDetails"]["relatedPlaylists"]["uploads"]
    since = now - timedelta(days=LOOKBACK_DAYS)
    ids, page = [], None
    while True:
        params = {"part": "contentDetails", "playlistId": uploads, "maxResults": 50}
        if page:
            params["pageToken"] = page
        res = await get("playlistItems", **params)
        items = res.get("items") or []
        recent = [i["contentDetails"]["videoId"] for i in items
                  if _dt(i["contentDetails"].get("videoPublishedAt") or now.isoformat()) >= since]
        ids += recent
        page = res.get("nextPageToken")
        if not page or len(recent) < len(items):  # newest first: past the window
            break

    shorts = []
    for i in range(0, len(ids), 50):
        res = await get("videos", part="snippet,contentDetails,statistics", id=",".join(ids[i:i + 50]))
        for v in res.get("items") or []:
            duration = parse_iso_duration(v["contentDetails"].get("duration"))
            if 0 < duration <= SHORT_MAX_SECONDS:
                shorts.append({"id": v["id"], "title": v["snippet"].get("title", ""),
                               "published_at": v["snippet"]["publishedAt"], "duration": duration,
                               "views": int(v["statistics"].get("viewCount") or 0)})

    # Retention comes from the Analytics API, which lags a couple of days.
    for i in range(0, len(shorts), 50):
        chunk = shorts[i:i + 50]
        r = await client.get("https://youtubeanalytics.googleapis.com/v2/reports", headers=headers, params={
            "ids": "channel==MINE", "startDate": since.date().isoformat(), "endDate": now.date().isoformat(),
            "metrics": "views,engagedViews,averageViewPercentage,averageViewDuration,likes,subscribersGained",
            "dimensions": "video", "filters": "video==" + ",".join(s["id"] for s in chunk),
        })
        r.raise_for_status()
        by_id = {row[0]: row for row in r.json().get("rows") or []}
        for s in chunk:
            row = by_id.get(s["id"])
            if row:
                s.update(engaged=row[2], avg_view_pct=row[3], avg_view_s=row[4], likes=row[5], subs_gained=row[6])
    return shorts


def _ask_llm(prompt: str) -> List[str]:
    from pydantic import BaseModel

    import llm_backend

    class Rules(BaseModel):
        rules: List[str]

    if llm_backend.active():
        parsed, _ = llm_backend.generate_json(prompt, Rules)
    else:
        from google import genai
        from google.genai import types as genai_types
        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        resp = client.models.generate_content(
            model=os.environ.get("GEMINI_MODEL") or "gemini-3.1-flash-lite", contents=prompt,
            config=genai_types.GenerateContentConfig(response_mime_type="application/json",
                                                     response_schema=Rules))
        parsed = json.loads(resp.text)
    return [str(r).strip()[:200] for r in (parsed.get("rules") or []) if str(r).strip()][:MAX_RULES]


async def run_once() -> dict:
    import httpx

    now = datetime.now(timezone.utc)
    async with httpx.AsyncClient(timeout=30) as client:
        token = await _access_token(client)
        shorts = await fetch_shorts(client, token, now)
    mature = matured(match_posts(shorts, load_posts()), now)
    data = step_experiment(load_learnings(), mature, now)
    winners, flops = winners_and_flops(mature)
    import llm_backend
    if winners and not (llm_backend.active() or os.environ.get("GEMINI_API_KEY")):
        # Self-host sends the Gemini key per request from the dashboard; this loop has none.
        print("⚠️ yt_performance: no GEMINI_API_KEY in .env, skipping the learned rules "
              "(stall checks and experiments still run)")
    elif winners:
        data["rules"] = await asyncio.to_thread(_ask_llm, learner_prompt(winners, flops))
    data["updated_at"] = now.isoformat()
    data["shorts_seen"] = len(shorts)
    save_learnings(data)
    print(f"📈 yt_performance: {len(shorts)} shorts, {len(mature)} matured, "
          f"{len(data.get('rules') or [])} rules, experiment: {active_experiment(data) or 'none'}")
    return data


async def loop() -> None:
    """Daily run; idle unless the YouTube credentials are set."""
    if not configured():
        return
    while True:
        last = load_learnings().get("updated_at")
        wait = RUN_EVERY_SECONDS - (time.time() - _dt(last).timestamp()) if last else 0
        if wait > 0:
            await asyncio.sleep(wait)
        try:
            await run_once()
        except Exception as e:
            print(f"⚠️ yt_performance run failed: {e}")
            await asyncio.sleep(3600)
