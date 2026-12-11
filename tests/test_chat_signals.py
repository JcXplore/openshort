"""Chat reactions lead clip selection: parsing the replay, finding the bursts,
the "Most replayed" fallback, and get_viral_clips clipping around them."""
import json
import random

import pytest

import chat_signals as cs
from clip_selection import shortlist_target as cs_target


def _line(t, author, *runs):
    return json.dumps({"replayChatItemAction": {"videoOffsetTimeMsec": str(int(t * 1000)), "actions": [
        {"addChatItemAction": {"item": {"liveChatTextMessageRenderer": {
            "authorExternalChannelId": author, "message": {"runs": list(runs)}}}}}]}})


def _chat(rate_per_min, duration, bursts=(), burst_people=40, seed=1):
    """A steady chat plus bursts: ``bursts`` are (second, hype) pairs where
    ``burst_people`` different people write within 6 s."""
    rnd = random.Random(seed)
    msgs = []
    t = 0.0
    while t < duration:
        t += rnd.expovariate(rate_per_min / 60.0)
        msgs.append({"t": t, "author": f"u{rnd.randrange(100000)}", "text": "hi", "hype": False})
    for at, hype in bursts:
        for k in range(burst_people):
            msgs.append({"t": at + rnd.random() * 6, "author": f"b{at}_{k}",
                         "text": "LMAO" if hype else "ok", "hype": hype})
    return sorted(msgs, key=lambda m: m["t"])


class TestParse:
    def test_text_and_emoji_runs_and_hype(self):
        lines = [
            _line(12.5, "A", {"text": "no way "}, {"emoji": {"emojiId": "😂", "shortcuts": [":face_with_tears_of_joy:"]}}),
            _line(13.0, "B", {"text": "nice weather"}),
            _line(14.0, "C", {"text": "LMFAOOO"}),
            "not json",
            json.dumps({"replayChatItemAction": {"videoOffsetTimeMsec": "15000", "actions": [
                {"addChatItemAction": {"item": {"liveChatPaidMessageRenderer": {}}}}]}}),
        ]
        got = cs.parse_live_chat(lines)
        assert [(m["t"], m["author"], m["hype"]) for m in got] == [
            (12.5, "A", True), (13.0, "B", False), (14.0, "C", True)]
        assert got[0]["text"] == "no way 😂"


class TestChatMoments:
    def test_finds_the_bursts_strongest_first(self):
        msgs = _chat(30, 1800, bursts=[(400, True), (1200, False)])
        got = cs.chat_moments(msgs, 1800)
        assert len(got) == 2
        assert abs(got[0]["at"] - 403) < 8          # the hype burst ranks first
        assert abs(got[1]["at"] - 1203) < 8
        assert all(m["source"] == "chat" for m in got)

    def test_one_spammer_is_not_a_reaction(self):
        msgs = _chat(30, 900)
        msgs += [{"t": 300 + i * 0.2, "author": "spam", "text": "LMAO", "hype": True}
                 for i in range(100)]
        assert cs.chat_moments(sorted(msgs, key=lambda m: m["t"]), 900) == []

    def test_wild_is_relative_to_the_streams_own_pace(self):
        # 40 people in 6 s is nothing on a chat already doing 1000 a minute.
        assert cs.chat_moments(_chat(1000, 900, bursts=[(400, False)]), 900) == []
        assert cs.chat_moments(_chat(10, 900, bursts=[(400, False)]), 900)

    def test_close_peaks_merge_and_quiet_chat_gives_nothing(self):
        msgs = _chat(20, 900, bursts=[(400, True), (415, True)])
        assert len(cs.chat_moments(msgs, 900)) == 1
        assert cs.chat_moments(_chat(20, 900), 900) == []
        assert cs.chat_moments([], 900) == []


def test_heatmap_peaks_strongest_first():
    pts = [{"start_time": i * 20, "end_time": i * 20 + 20, "value": v}
           for i, v in enumerate([0.1, 0.3, 0.9, 0.4, 0.2, 0.6, 1.0, 0.5, 0.1])]
    got = cs.heatmap_moments(pts)
    assert [m["at"] for m in got] == [130.0, 50.0]
    assert got[0]["source"] == "most_replayed"
    assert cs.heatmap_moments(None) == []


def test_shift_moments_into_the_clipped_stretch():
    ms = [{"at": 100.0, "source": "chat"}, {"at": 700.0, "source": "chat"}, {"at": 2000.0, "source": "chat"}]
    assert [m["at"] for m in cs.shift_moments(ms, 600, duration=1000)] == [100.0]


def test_moment_windows_put_the_setup_before_a_chat_peak():
    transcript = {"segments": [{"start": 280, "end": 290, "text": "watch this"},
                               {"start": 900, "end": 905, "text": "far away"}]}
    ms = [{"at": 300.0, "source": "chat"}, {"at": 50.0, "source": "most_replayed"},
          {"at": 990.0, "source": "chat"}]
    ws = cs.moment_windows(ms, transcript, 1000, window_seconds=90, count=3)
    assert [w["chat_rank"] for w in ws] == [2, 1, 3]           # time order
    w1 = next(w for w in ws if w["chat_rank"] == 1)
    assert (w1["start"], w1["end"]) == (300 - 67.5, 300 + 22.5)  # 3/4 before the peak
    assert w1["text"] == "watch this"
    w2 = next(w for w in ws if w["chat_rank"] == 2)
    assert (w2["start"], w2["end"]) == (5.0, 95.0)              # replay peak centred
    w3 = next(w for w in ws if w["chat_rank"] == 3)
    assert w3["end"] == 1000 and w3["end"] - w3["start"] == 90  # kept inside the video
    assert len(cs.moment_windows(ms, transcript, 1000, 90, count=1)) == 1


def test_fetch_is_youtube_only_and_switchable(monkeypatch):
    assert not cs.is_youtube("https://www.twitch.tv/videos/123")
    assert cs.is_youtube("https://www.youtube.com/watch?v=x")
    assert cs.MomentFetch("https://www.twitch.tv/videos/123").result() == []
    assert cs.MomentFetch(None).result() == []
    monkeypatch.setenv("CHAT_SIGNAL", "0")
    assert cs.MomentFetch("https://www.youtube.com/watch?v=x").result() == []


def test_result_shifts_into_a_partial_source(monkeypatch):
    monkeypatch.setattr(cs, "fetch_moments", lambda url: [{"at": 700.0, "source": "chat"}])
    monkeypatch.setenv("MAX_SOURCE_MINUTES", "30")
    monkeypatch.setenv("SOURCE_START_SECONDS", "600")
    assert cs.MomentFetch("https://www.youtube.com/watch?v=x").result() == [
        {"at": 100.0, "source": "chat"}]


class TestChatLeadsSelection:
    def _run(self, monkeypatch, chat_moments):
        main = pytest.importorskip("main")
        monkeypatch.setenv("GEMINI_API_KEY", "test")
        monkeypatch.setattr(main.genai, "Client", lambda **kw: None)
        monkeypatch.setattr(main.llm_backend, "active", lambda: False)
        stages = {}

        def fake_split(client, model, windows, build, schema, key, costs, stage):
            stages[stage] = [dict(w) for w in windows]
            if key == "windows":
                return [{"id": w["id"], "score": 50} for w in windows]
            return [{"start": w["start"] + 5, "end": w["start"] + 40, "predicted_score": 80,
                     "source_window_id": w["id"]} for w in windows]
        monkeypatch.setattr(main, "_run_stage_split", fake_split)
        words = [{"word": f" w{i}", "start": float(i), "end": i + 0.5} for i in range(0, 1800, 2)]
        transcript = {"language": "en", "segments": [
            {"start": float(s), "end": float(s + 60), "text": "talk",
             "words": [w for w in words if s <= w["start"] < s + 60]} for s in range(0, 1800, 60)]}
        return main.get_viral_clips(transcript, 1800.0, chat_moments=chat_moments), stages

    def test_chat_spikes_lead_and_the_transcript_fills_the_rest(self, monkeypatch):
        moments = [{"at": 1500.0, "source": "chat", "z": 9}, {"at": 300.0, "source": "chat", "z": 7}]
        result, stages = self._run(monkeypatch, moments)
        detail = stages["detail"]
        peaks = [w for w in detail if "chat_peak_at" in w]
        assert [w["chat_peak_at"] for w in peaks] == [300.0, 1500.0]
        assert all(w["start"] < w["chat_peak_at"] < w["end"] for w in peaks)
        # 2 spikes in 30 min used to mean 2 clips: transcript windows top it up,
        # none of them overlapping a spike's window.
        fill = [w for w in detail if "chat_peak_at" not in w]
        assert len(detail) == cs_target(1800.0) and fill
        assert all(not (f["start"] < p["end"] and p["start"] < f["end"]) for f in fill for p in peaks)
        assert "score" in stages
        assert len(result["shorts"]) >= 2

    def test_enough_chat_spikes_skip_scoring(self, monkeypatch):
        moments = [{"at": 60.0 + 170 * i, "source": "chat", "z": 9 - i * 0.1} for i in range(10)]
        _result, stages = self._run(monkeypatch, moments)
        assert "score" not in stages
        assert all("chat_peak_at" in w for w in stages["detail"])

    def test_without_moments_the_transcript_still_decides(self, monkeypatch):
        _result, stages = self._run(monkeypatch, [])
        assert "score" in stages
        assert all("chat_peak_at" not in w for w in stages["detail"])


def test_best_window_takes_the_stretch_with_the_most_chat():
    ms = [{"at": 300.0, "z": 7}, {"at": 15000.0, "z": 9}, {"at": 16000.0, "z": 8},
          {"at": 17500.0, "z": 6}]
    # An hour: the three late spikes beat the one early.
    assert cs.best_window(ms, 3600) == 15000.0 - 60
    # Nothing to go on, or the start is as good: the first stretch.
    assert cs.best_window([], 3600) == 0.0
    assert cs.best_window([{"at": 100.0, "z": 5}, {"at": 9000.0, "z": 5}], 3600) == 0.0
    # Just past the start: no lead before 0.
    assert cs.best_window([{"at": 20.0, "z": 1}, {"at": 9000.0, "z": 0.5}], 600) == 0.0


def test_raw_is_the_whole_streams_time(monkeypatch):
    monkeypatch.setattr(cs, "fetch_moments", lambda url: [{"at": 700.0, "source": "chat"}])
    monkeypatch.setenv("MAX_SOURCE_MINUTES", "30")
    monkeypatch.setenv("SOURCE_START_SECONDS", "600")
    assert cs.MomentFetch("https://www.youtube.com/watch?v=x").raw() == [
        {"at": 700.0, "source": "chat"}]
