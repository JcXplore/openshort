from datetime import datetime, timedelta, timezone

import pytest

import yt_performance as yp

NOW = datetime(2026, 12, 8, tzinfo=timezone.utc)


def short(i, views, days_ago=10, title=None):
    return {"id": f"v{i}", "title": title or f"t{i}", "duration": 30, "views": views,
            "published_at": (NOW - timedelta(days=days_ago)).isoformat()}


@pytest.fixture(autouse=True)
def perf_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(yp, "PERF_DIR", str(tmp_path / ".performance"))


def test_parse_iso_duration():
    assert yp.parse_iso_duration("PT1M5S") == 65
    assert yp.parse_iso_duration("PT45S") == 45
    assert yp.parse_iso_duration("P0D") == 0
    assert yp.parse_iso_duration("junk") == 0


def test_matured_skips_young_shorts_and_sorts_oldest_first():
    out = yp.matured([short(1, 100, days_ago=1), short(2, 100, days_ago=5), short(3, 100, days_ago=10)], NOW)
    assert [s["id"] for s in out] == ["v3", "v2"]
    assert out[1]["score"] == 100  # total views, not views per day


def test_learner_rows_carry_rates():
    s = dict(short(1, 200), score=200, engaged=90, likes=10, subs_gained=2, avg_view_pct=70)
    prompt = yp.learner_prompt([s], [])
    assert '"stayed_pct": 45.0' in prompt and '"likes_per_1k": 50.0' in prompt and '"subs_per_1k": 10.0' in prompt


def test_stall_needs_15_and_a_drop():
    flat = yp.matured([short(i, 1000, days_ago=40 - i) for i in range(15)], NOW)
    assert not yp.is_stalled(flat[:14])
    assert not yp.is_stalled(flat)
    dropping = yp.matured([short(i, 1000 if i < 10 else 10, days_ago=40 - i) for i in range(15)], NOW)
    assert yp.is_stalled(dropping)


def test_match_posts_by_title_after_post_time():
    shorts = [short(1, 10, days_ago=10, title="Same Title"), short(2, 10, days_ago=2, title="same  title")]
    posts = [{"title": "Same Title", "posted_at": (NOW - timedelta(days=3)).isoformat(), "hook": "h"}]
    out = {s["id"]: s for s in yp.match_posts(shorts, posts)}
    assert "post" not in out["v1"]  # published before the post was sent
    assert out["v2"]["post"]["hook"] == "h"


def test_experiment_starts_on_stall_then_is_kept_when_it_beats_baseline():
    base = [short(i, 1000 if i < 10 else 10, days_ago=60 - i) for i in range(15)]
    data = yp.step_experiment({}, yp.matured(base, NOW), NOW)
    name = data["experiment"]["name"]
    assert name == yp.EXPERIMENTS[0]
    tagged = [dict(short(20 + i, 5000, days_ago=10 - i), post={"experiment": name}) for i in range(5)]
    data = yp.step_experiment(data, yp.matured(base + tagged, NOW), NOW)
    assert data["experiment"] is None or data["experiment"]["name"] != name
    assert data["kept"] == [name]
    assert data["experiment_history"][0]["result"] == "kept"


def test_experiment_dropped_when_worse_and_not_retried():
    exp = {"name": yp.EXPERIMENTS[0], "started_at": NOW.isoformat(), "baseline": 1000}
    tagged = [dict(short(i, 1, days_ago=5), post={"experiment": exp["name"]}) for i in range(5)]
    data = yp.step_experiment({"experiment": exp}, yp.matured(tagged, NOW), NOW)
    assert data["kept"] == [] and data["experiment_history"][0]["result"] == "dropped"
    stalled = [short(i, 1000 if i < 10 else 10, days_ago=60 - i) for i in range(15)]
    data = yp.step_experiment(data, yp.matured(stalled, NOW), NOW)
    assert data["experiment"]["name"] == yp.EXPERIMENTS[1]


def test_prompt_block_empty_without_learnings_and_lists_rules():
    assert yp.prompt_block() == ""
    yp.save_learnings({"rules": ["Open on the scream."], "kept": ["k"],
                       "experiment": {"name": "Try X", "started_at": NOW.isoformat()}})
    block = yp.prompt_block()
    assert "- Open on the scream." in block and "- k" in block
    assert "THIS WEEK'S EXPERIMENT" in block and "Try X" in block
    assert yp.active_experiment() == "Try X"


def test_record_post_appends_and_never_raises(monkeypatch):
    yp.record_post({"title": "a"})
    yp.record_post({"title": "b"})
    assert [p["title"] for p in yp.load_posts()] == ["a", "b"]
    monkeypatch.setattr(yp, "PERF_DIR", "\0bad")
    yp.record_post({"title": "c"})  # swallowed


def test_winners_and_flops_split():
    mature = yp.matured([short(i, i * 100) for i in range(10)], NOW)
    winners, flops = yp.winners_and_flops(mature)
    assert winners[0]["id"] == "v9" and flops[-1]["id"] == "v0"
    assert len(winners) == len(flops) == 2
