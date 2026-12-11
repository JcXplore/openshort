"""The one auto hook look (hooks "headline"): its key word, its size and
lines, when it shows, where it sits, and the captions waiting for it."""
import json
import re

import pytest

import hooks
import subtitles


@pytest.mark.parametrize("text,keyword,want", [
    ("We just found the alien in GTA!", "alien", "ALIEN"),
    ("We just found the alien in GTA!", "", "ALIEN"),            # longest, later on a tie
    ("97% of people miss this", None, "97%"),                    # a figure wins
    ("Was it that easy the whole time?", "banana", "WHOLE"),     # keyword not in the hook
    ("Once I see Bigfoot, say Bigfoot!", None, "BIGFOOT"),
])
def test_headline_keyword(text, keyword, want):
    assert hooks.headline_keyword(text, keyword) == want


def test_headline_fits_two_lines_inside_the_frame(tmp_path):
    from PIL import Image
    out = str(tmp_path / "h.png")
    _, w, h = hooks.create_hook_image("We just found the alien in GTA!", 972, out,
                                      style="headline", keyword="alien")
    assert w <= 1080 and Image.open(out).size == (w, h)
    # The longest hook the prompts allow (10 words) shrinks first, then takes
    # a third line at most, and never runs past the frame.
    _, w2, h2 = hooks.create_hook_image(
        "The demons bought the club! Get your gun out now", 972, out, style="headline")
    assert w2 <= 1080 and h2 <= h * 1.6


def test_the_key_word_is_yellow(tmp_path):
    from PIL import Image
    out = str(tmp_path / "h.png")
    hooks.create_hook_image("ALIEN", 972, out, style="headline", keyword="alien")
    px = Image.open(out).convert("RGBA").getdata()
    assert any(p[3] == 255 and p[:3] == hooks.HEADLINE_KEY_COLOR for p in px)
    hooks.create_hook_image("ALIEN", 972, out, style="headline", keyword="alien")
    hooks.create_hook_image("THE", 972, out, style="headline", keyword="nothing")
    px = Image.open(out).convert("RGBA").getdata()
    # "THE" is filler but the only word: it is the key word, still yellow.
    assert any(p[:3] == hooks.HEADLINE_KEY_COLOR for p in px if p[3] == 255)


def test_animated_overlay_pops_and_fades_around_its_centre():
    g = hooks._overlay_graph(100, 900, 2.9, (880, 300))
    assert "scale=w='trunc(iw*min(1,0.8+0.2*t/0.15)/2)*2'" in g
    assert "fade=t=out:st=2.78:d=0.12:alpha=1" in g
    assert "overlay=x='540-w/2':y='1050-h/2'" in g and "between(t,0,2.9)" in g
    assert hooks._image_input("a.png", (1, 1)) == ["-loop", "1", "-i", "a.png"]
    # The old looks are unchanged.
    assert hooks._overlay_graph(1, 2, 5.0) == "[0:v][1:v]overlay=1:2:enable='between(t,0,5.0)'"
    assert hooks._image_input("a.png") == ["-i", "a.png"]


def test_recipe_keeps_the_animation_and_rejects_garbage(tmp_path, monkeypatch):
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"x")
    png = tmp_path / "h.png"
    png.write_bytes(b"x")
    out = tmp_path / "hooked_1_clip.mp4"
    hooks._write_recipe(str(out), str(src), str(png), 10, 20, 2.5, (300, 100))
    json_path, _ = hooks.recipe_paths(str(tmp_path), out.name)
    assert json.load(open(json_path))["size"] == [300, 100]
    seen = {}

    def fake_run(cmd, video, outputs):
        seen["cmd"] = cmd
        open(outputs[0], "wb").close()
        return type("R", (), {"returncode": 0})()
    monkeypatch.setattr(hooks, "_run_encode", fake_run)
    assert hooks.materialize(str(tmp_path), out.name)
    assert "-loop" in seen["cmd"] and "fade=t=out" in " ".join(seen["cmd"])
    out.unlink()
    json.dump({"source": "clip.mp4", "x": 1, "y": 2, "duration": 2, "size": ["a", 1]},
              open(json_path, "w"))
    assert not hooks.materialize(str(tmp_path), out.name)


def test_hook_seconds_and_line(monkeypatch):
    main = pytest.importorskip("main")
    monkeypatch.delenv("AUTO_HOOK_SECONDS", raising=False)
    assert main.hook_seconds("We just found the alien in GTA!") == 2.9
    assert main.hook_seconds("Wow") == 1.5
    assert main.hook_seconds(" ".join(["w"] * 12)) == 3.0
    monkeypatch.setenv("AUTO_HOOK", "1")
    assert main.hook_hold({"viral_hook_text": "Wow"}) == 1.5
    assert main.hook_hold({"viral_hook_text": ""}) == 0.0
    monkeypatch.setenv("AUTO_HOOK", "0")
    assert main.hook_hold({"viral_hook_text": "Wow"}) == 0.0
    streamer = [{"start": 0, "end": 9, "layout": "streamer_half", "seam": 0.5083}]
    assert main._hook_line(streamer) == 0.5083
    assert main._hook_line([{"start": 0, "end": 9, "layout": "track"}]) is None
    assert main._hook_line(None) is None


def test_captions_wait_for_the_hook_and_streamer_size(tmp_path):
    words = [{"word": f" w{i}", "start": i * 0.5, "end": i * 0.5 + 0.4} for i in range(10)]
    t = {"language": "en", "segments": [{"start": 0, "end": 5, "words": words}]}
    out = tmp_path / "s.ass"
    assert subtitles.generate_ass(t, 0.0, 5.0, str(out), max_chars=3, hide_before=2.9)
    starts = [l.split(",")[1] for l in out.read_text(encoding="utf-8-sig").splitlines()
              if l.startswith("Dialogue:")]
    assert starts and min(starts) >= "0:00:02.90"
    style = subtitles.STREAMER_CAPTION_STYLE
    assert style["font_size"] == 29 and style["max_chars"] == 14
    assert style["max_chars"] <= subtitles.line_budget(style["font_name"], style["font_size"])
