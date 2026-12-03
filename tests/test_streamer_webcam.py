"""The streamer layout's webcam: its real edges from a stream's frames, the
per-job lock file, the border-based scene check and the crop staying inside."""
import json

import numpy as np
import pytest

import camera_inset as ci
import gpu_render

W, H, OW, OH = 1920, 1080, 1080, 1920
RECT = (0, 388, 432, 294)          # the real webcam on the GTA stream
PERSON = ((85, 469, 216, 86), False)


def _frames(n=16, seed=0, dark=False):
    """Moving 'gameplay' everywhere, a static webcam window with a person
    moving a little inside it, and a white view counter right under it."""
    rnd = np.random.default_rng(seed)
    # A room: smooth light and shade with a little sensor grain.
    yy, xx = np.mgrid[0:RECT[3], 0:RECT[2]]
    room = (70 + 30 * np.sin(xx / 37.0) * np.cos(yy / 23.0)
            + rnd.uniform(-4, 4, (RECT[3], RECT[2]))).astype("float32")
    if dark:
        room *= 0.15
    out = []
    for k in range(n):
        f = rnd.uniform(0, 255, (H, W)).astype("float32")
        f = (f + np.roll(f, 1, axis=1) + np.roll(f, 1, axis=0)) / 3   # gameplay texture
        x, y, w, h = RECT
        f[y:y + h, x:x + w] = room
        f[470:600, 120 + k * 3:300 + k * 3] = 30 if dark else 200     # the person, moving
        f[y + h:y + h + 40, 0:240] = 255                               # view counter
        out.append(f)
    return out


def test_webcam_rect_finds_the_window_edges():
    got = ci.webcam_rect(_frames(), PERSON[0])
    assert got is not None
    for a, b in zip(got, RECT):
        assert abs(a - b) <= 2, (got, RECT)


def test_webcam_rect_needs_frames_and_a_person():
    assert ci.webcam_rect(_frames(2), PERSON[0]) is None
    assert ci.webcam_rect(_frames(), None) is None


def test_rect_present_sees_the_border_even_in_the_dark():
    assert ci.rect_present(_frames(3, dark=True), RECT)
    # Full-screen gameplay, no window: no border.
    rnd = np.random.default_rng(3)
    plain = [rnd.uniform(0, 255, (H, W)).astype("float32") for _ in range(3)]
    assert not ci.rect_present(plain, RECT)


def test_whole_webcam_over_its_blur_and_game_clears_it():
    for ratio in (1 / 3.0, 0.55):
        graph = ci.streamer_filtergraph(W, H, OW, OH, (0, 409, 323, 181), ratio, PERSON, RECT)
        bg, cam, game = gpu_render.layers_from_graph(graph, W, H, OW, OH)
        band_h = game["dst"][1]
        rx, ry, rw, rh = RECT
        # The blur fills the band, from inside the webcam only.
        assert bg["blur"] and bg["dst"] == [0, 0, OW, band_h]
        assert rx <= bg["src"][0] and bg["src"][0] + bg["src"][2] <= rx + rw
        # The whole webcam, unstretched, inside the band.
        assert cam["src"] == [rx, ry, rw, rh]
        x, y, w, h = cam["dst"]
        assert 0 <= y and y + h <= band_h and w <= OW
        assert w / h == pytest.approx(rw / rh, rel=0.02)
        assert game["src"][0] >= rx + rw


def test_lock_round_trip_and_garbage(tmp_path):
    clip = str(tmp_path / "temp_clip_1.mp4")
    (tmp_path / ci.LOCK_FILE).write_text(json.dumps(
        {"box": [0, 409, 323, 181], "person": [85, 469, 216, 86], "is_face": False,
         "rect": [0, 388, 432, 294]}))
    lock = ci.read_lock(clip)
    assert lock == {"box": (0, 409, 323, 181), "person": ((85, 469, 216, 86), False),
                    "rect": (0, 388, 432, 294)}
    # Data from the job directory is numbers or nothing.
    (tmp_path / ci.LOCK_FILE).write_text(json.dumps(
        {"box": [0, 409, 323, 181], "person": "x", "rect": ["a", 1, 2, 3]}))
    assert ci.read_lock(clip) == {"box": (0, 409, 323, 181), "person": None, "rect": None}
    (tmp_path / ci.LOCK_FILE).write_text("[1,2]")
    assert ci.read_lock(clip) is None
    (tmp_path / ci.LOCK_FILE).unlink()
    assert ci.read_lock(clip) is None


def test_overlay_bars_far_away_do_not_become_the_webcam():
    # The real stream: thin bars across the whole screen at the top and the
    # bottom are stronger lines than the webcam's own border.
    frames = _frames()
    for f in frames:
        f[60, :] = 0
        f[59, :] = 255
        f[1050, :] = 255
        f[1051, :] = 0
    got = ci.webcam_rect(frames, PERSON[0])
    assert got is not None
    for a, b in zip(got, RECT):
        assert abs(a - b) <= 2, (got, RECT)
