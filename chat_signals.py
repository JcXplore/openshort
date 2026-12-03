"""Where a stream's chat went wild, as the moments to clip.

A finished YouTube livestream keeps its chat replay: every message with the
second of the video it was sent at. A burst of messages from many people at
once, heavy with laughter and hype, marks a moment the audience reacted to,
and on gameplay that is often a scream over ten seconds of nobody talking,
which a transcript ranks low. So when a replay exists the chat LEADS: its
spikes are the windows the detail pass clips (main.get_viral_clips), with no
transcript scoring pass in front of them.

Without a replay (the channel switched it off, or the stream is still live,
when YouTube only serves chat from the moment you start listening) the
fallback is YouTube's "Most replayed" graph: the stretches viewers went back
to. Twitch has no official way to read a VOD's chat; its signal stays the
viewer clips in twitch_signals.

Best effort throughout: no replay, no graph, a network error, a slow download
past CHAT_FETCH_TIMEOUT, and the job carries on exactly as before.

The pure helpers (``parse_live_chat``, ``chat_moments``, ``heatmap_moments``,
``shift_moments``, ``moment_windows``) are unit-tested.
"""
import json
import math
import os
import re
import tempfile
import threading
from typing import List, Optional
from urllib.parse import urlparse

# Chat reacts after the moment: people see it, then type. Measured on stream
# clips the burst peaks a few seconds after the action, so a window keeps most
# of its length BEFORE the peak (MOMENT_LEAD of it), for the setup.
MOMENT_LEAD = 0.75

BIN_SECONDS = 2            # chat is counted in 2 s bins
BURST_SECONDS = 8          # a reaction is judged over 8 s of chat
BASELINE_SECONDS = 300     # "normal pace" is the median of the surrounding 5 min
# Poisson z of a burst over its baseline to count as wild. 6, not 4: a 5 h
# stream has ~9000 bins, and at 4 an ordinary chat threw a fluke "moment"
# every few hundred bins; real reactions score 20+.
MIN_Z = 6.0
MIN_BURST = 6.0            # and at least this much weighted chat in the burst
MIN_GAP_SECONDS = 45       # two moments closer than this are one moment
AUTHOR_COOLDOWN = 5.0      # one person counts once per 5 s, however fast they spam
HYPE_BONUS = 0.5           # a laughing / hype message counts 1.5

# Laughter and hype in any of the ways chat writes them. Lower-cased text.
_HYPE = re.compile(
    r"(lmf?ao+|lol+|rofl|haha|hehe|jaja|kek|kekw|omegalul|lul|xd+\b|💀|😂|🤣|😭|🔥|"
    r"\bw+\b|\bomg+\b|\bno+ way\b|\bbro+\b|\?{3,}|!{3,}|pog|clip (it|that))")
_EMOJI_HYPE = {"face_with_tears_of_joy", "rolling_on_the_floor_laughing", "skull",
               "loudly_crying_face", "fire"}

FETCH_TIMEOUT = float(os.environ.get("CHAT_FETCH_TIMEOUT", "900"))
_YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be",
                  "music.youtube.com"}


# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #
def parse_live_chat(lines) -> List[dict]:
    """``[{"t", "author", "text", "hype"}]`` from yt-dlp's ``live_chat.json``
    (one JSON object per line). Only ordinary text messages: Super Chats,
    memberships and other paid or system items are left out, because a run of
    donation alerts is not the audience reacting to the stream."""
    out = []
    for line in lines:
        try:
            obj = json.loads(line)
            replay = obj.get("replayChatItemAction") or {}
            t = float(replay.get("videoOffsetTimeMsec")) / 1000.0
        except (ValueError, TypeError, AttributeError):
            continue
        for action in replay.get("actions") or []:
            item = ((action or {}).get("addChatItemAction") or {}).get("item") or {}
            msg = item.get("liveChatTextMessageRenderer")
            if not msg:
                continue
            parts, hype = [], False
            for run in (msg.get("message") or {}).get("runs") or []:
                if "text" in run:
                    parts.append(str(run["text"]))
                elif "emoji" in run:
                    emoji = run["emoji"] or {}
                    names = " ".join(emoji.get("shortcuts") or []) + " " + str(emoji.get("emojiId", ""))
                    parts.append(str(emoji.get("emojiId", "")))
                    if any(n in names for n in _EMOJI_HYPE):
                        hype = True
            text = "".join(parts).strip()
            hype = hype or bool(_HYPE.search(text.lower()))
            out.append({"t": t, "author": str(msg.get("authorExternalChannelId") or ""),
                        "text": text, "hype": hype})
    out.sort(key=lambda m: m["t"])
    return out


def chat_moments(messages: List[dict], duration: Optional[float] = None,
                 limit: int = 20) -> List[dict]:
    """The bursts where chat went wild: ``[{"at", "z", "burst", "source"}]``,
    strongest first. ``at`` is when the burst peaked (seconds of the video).

    Each message weighs 1 (1.5 with laughter or hype), one person at most once
    per AUTHOR_COOLDOWN, so one spammer is not a reaction. A burst is the
    weighted chat over BURST_SECONDS; it is wild when it stands MIN_Z Poisson
    deviations above the median pace of the surrounding BASELINE_SECONDS (a
    big stream's busy minute and a small stream's busy minute both count), and
    holds at least MIN_BURST.
    """
    if not messages:
        return []
    end = float(duration or 0) or messages[-1]["t"] + 1
    n = int(math.ceil(end / BIN_SECONDS)) + 1
    bins = [0.0] * n
    last_seen = {}
    for m in messages:
        t = m["t"]
        if t < 0 or t > end:
            continue
        who = m.get("author") or None
        if who is not None:
            if t - last_seen.get(who, -1e9) < AUTHOR_COOLDOWN:
                continue
            last_seen[who] = t
        bins[int(t // BIN_SECONDS)] += 1.0 + (HYPE_BONUS if m.get("hype") else 0.0)

    width = max(1, BURST_SECONDS // BIN_SECONDS)
    burst = [0.0] * n
    running = 0.0
    for i in range(n):
        running += bins[i]
        if i >= width:
            running -= bins[i - width]
        burst[i] = running

    # Median of the bursts around each bin, sampled every 10 bins and held:
    # exact per-bin medians over a 5 h stream cost minutes, and the pace of a
    # chat does not change within 20 s.
    half = max(1, BASELINE_SECONDS // BIN_SECONDS // 2)
    step = 10
    baseline = [0.0] * n
    for i in range(0, n, step):
        around = sorted(burst[max(0, i - half):min(n, i + half + 1)])
        med = around[len(around) // 2] if around else 0.0
        for j in range(i, min(n, i + step)):
            baseline[j] = med

    candidates = []
    for i in range(n):
        b = burst[i]
        if b < MIN_BURST:
            continue
        z = (b - baseline[i]) / math.sqrt(baseline[i] + 1.0)
        if z >= MIN_Z:
            candidates.append((z, i))
    candidates.sort(reverse=True)

    picked = []
    for z, i in candidates:
        # The burst at bin i covers the BURST_SECONDS ending there.
        at = (i + 1) * BIN_SECONDS - BURST_SECONDS / 2.0
        if any(abs(at - p["at"]) < MIN_GAP_SECONDS for p in picked):
            continue
        picked.append({"at": round(max(0.0, at), 1), "z": round(z, 2),
                       "burst": round(burst[i], 1), "source": "chat"})
        if len(picked) >= limit:
            break
    return picked


def heatmap_moments(heatmap, limit: int = 20, min_value: float = 0.5) -> List[dict]:
    """Peaks of YouTube's "Most replayed" graph, strongest first, in the same
    shape as chat_moments. Points are ``{"start_time", "end_time", "value"}``
    with value 0..1; a peak is a point higher than both neighbours."""
    pts = []
    for p in heatmap or []:
        try:
            pts.append(((float(p["start_time"]) + float(p["end_time"])) / 2.0, float(p["value"])))
        except (KeyError, TypeError, ValueError):
            continue
    pts.sort()
    peaks = []
    for k, (at, v) in enumerate(pts):
        left = pts[k - 1][1] if k > 0 else -1.0
        right = pts[k + 1][1] if k + 1 < len(pts) else -1.0
        if v >= min_value and v >= left and v >= right:
            peaks.append((v, at))
    peaks.sort(reverse=True)
    out = []
    for v, at in peaks:
        if any(abs(at - p["at"]) < MIN_GAP_SECONDS for p in out):
            continue
        # z on the chat scale, so both kinds sort together if ever mixed.
        out.append({"at": round(at, 1), "z": round(v * 10, 2), "burst": None,
                    "source": "most_replayed"})
        if len(out) >= limit:
            break
    return out


def best_window(moments: List[dict], length: float, lead: float = 60.0) -> float:
    """Where a ``length``-second stretch of the stream catches the most chat:
    the start (seconds) whose window holds the largest total ``z``. Windows
    start ``lead`` seconds before a moment, so its setup is in too. 0 when
    there is nothing to go on or the start of the stream is as good."""
    best_start, best = 0.0, sum(m.get("z", 1.0) for m in moments if m["at"] < length)
    for m in moments:
        start = max(0.0, m["at"] - lead)
        total = sum(o.get("z", 1.0) for o in moments if start <= o["at"] < start + length)
        if total > best or (total == best and start < best_start):
            best_start, best = start, total
    return round(best_start, 1)


def shift_moments(moments: List[dict], start_seconds: float,
                  duration: Optional[float] = None) -> List[dict]:
    """Moments in the time of the file being clipped, which starts
    ``start_seconds`` into the stream when only a stretch was taken."""
    out = []
    for m in moments or []:
        at = float(m["at"]) - float(start_seconds or 0)
        if at < 0 or (duration and at > duration):
            continue
        out.append({**m, "at": round(at, 1)})
    return out


def moment_windows(moments: List[dict], transcript_result, video_duration: float,
                   window_seconds: float, count: int) -> List[dict]:
    """Detail-pass windows around the ``count`` strongest moments, in time
    order, shaped like clip_selection.build_transcript_windows' plus the chat
    fields the detail prompt reads (``chat_peak_at``, ``chat_source``,
    ``chat_rank``). A chat peak sits MOMENT_LEAD into its window, since the
    moment came before the reaction; a "most replayed" peak IS the moment, so
    it sits in the middle."""
    duration = float(video_duration or 0)
    segments = [(float(s.get("start", 0)), float(s.get("end", 0)), str(s.get("text") or "").strip())
                for s in (transcript_result or {}).get("segments", [])]
    width = min(float(window_seconds), duration) if duration else float(window_seconds)
    out = []
    for rank, m in enumerate(moments[:max(0, count)], start=1):
        at = float(m["at"])
        lead = MOMENT_LEAD if m.get("source") == "chat" else 0.5
        start = max(0.0, at - width * lead)
        if duration:
            start = min(start, max(0.0, duration - width))
        end = start + width
        text = " ".join(t for s, e, t in segments if t and e > start and s < end)
        out.append({"id": f"chat_{rank:03d}", "start": round(start, 3), "end": round(end, 3),
                    "text": text, "chat_peak_at": round(at, 1),
                    "chat_source": m.get("source", "chat"), "chat_rank": rank})
    out.sort(key=lambda w: w["start"])
    return out


# --------------------------------------------------------------------------- #
# YouTube
# --------------------------------------------------------------------------- #
def is_youtube(url) -> bool:
    try:
        return (urlparse(str(url or "").strip()).hostname or "").lower() in _YOUTUBE_HOSTS
    except ValueError:
        return False


def fetch_moments(url) -> List[dict]:
    """Moments of a YouTube video in its own seconds: chat spikes when a chat
    replay exists, else "Most replayed" peaks, else []. Never raises.

    No cookies are sent (the account's request budget belongs to downloads,
    yt_account), and the fetch runs inside ssrf_guard like every yt-dlp call.
    """
    if not is_youtube(url):
        return []
    try:
        import ssrf_guard
        import yt_dlp
        with tempfile.TemporaryDirectory(prefix="chat_") as tmp:
            opts = {"quiet": True, "no_warnings": True, "noprogress": True,
                    "skip_download": True, "noplaylist": True,
                    "writesubtitles": True, "subtitleslangs": ["live_chat"],
                    "outtmpl": os.path.join(tmp, "chat.%(ext)s")}
            with ssrf_guard.guarded(), yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=False)
                live = info.get("live_status") == "is_live"
                has_replay = "live_chat" in (info.get("subtitles") or {})
                if has_replay and not live:
                    print("   💬 Reading the stream's chat replay...")
                    ydl.process_info(info)
            path = os.path.join(tmp, "chat.live_chat.json")
            if os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    messages = parse_live_chat(f)
                moments = chat_moments(messages, info.get("duration"))
                print(f"   💬 Chat: {len(messages)} message(s), "
                      f"{len(moments)} moment(s) where it went wild.")
                if moments:
                    return moments
            elif live:
                print("   💬 Still live: YouTube serves no past chat yet.")
            elif info.get("was_live"):
                print("   💬 No chat replay on this stream.")
            moments = heatmap_moments(info.get("heatmap"))
            if moments:
                print(f"   📈 Using {len(moments)} 'Most replayed' peak(s) instead.")
            return moments
    except Exception as e:  # best effort: never fail a job over a hint
        print(f"   ℹ️ Chat signal unavailable ({type(e).__name__}: {e}).")
        return []


class MomentFetch:
    """``fetch_moments`` on a background thread from the start of the job: a
    long stream's chat takes minutes to page through, and the download and
    transcription take longer, so it is usually ready before it is needed."""

    def __init__(self, url, timeout: float = FETCH_TIMEOUT):
        self._moments: List[dict] = []
        self._done = threading.Event()
        self._timeout = timeout
        self._lock = threading.Lock()
        self._result = None
        if not is_youtube(url) or os.environ.get("CHAT_SIGNAL", "1").strip() == "0":
            self._done.set()
            return
        import time
        self._deadline = time.time() + timeout
        threading.Thread(target=self._run, args=(url,), daemon=True).start()

    def _run(self, url):
        try:
            self._moments = fetch_moments(url)
        finally:
            self._done.set()

    def raw(self) -> List[dict]:
        """The moments in the whole stream's time, waiting at most until the
        deadline (the source is not cut yet: this chooses where to cut)."""
        import time
        self._done.wait(max(0.0, getattr(self, "_deadline", 0) - time.time()))
        return list(self._moments) if self._done.is_set() else []

    def result(self) -> List[dict]:
        """The moments in the time of the file being clipped (SOURCE_START_SECONDS
        when only a stretch was taken), waiting at most until the deadline."""
        with self._lock:
            if self._result is not None:
                return self._result
            if not self._done.is_set():
                import time
                left = max(0.0, getattr(self, "_deadline", 0) - time.time())
                if left:
                    print(f"   💬 Waiting up to {left:.0f}s for the chat replay...")
                if not self._done.wait(left):
                    print("   ℹ️ Chat replay still downloading; clipping without it.")
                    self._result = []
                    return self._result
            start = 0.0
            if os.environ.get("MAX_SOURCE_MINUTES", "").strip():
                try:
                    start = float(os.environ.get("SOURCE_START_SECONDS", "0") or 0)
                except ValueError:
                    start = 0.0
            self._result = shift_moments(self._moments, start)
            return self._result
