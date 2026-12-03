"""Find the webcam inset in a screen recording, and frame the two apart.

The case: one source, the whole screen (a game, a desktop, an editor) with the
person composited into a corner. It is how OBS records and how every stream VOD
looks, and it is the case screencast_layout gets wrong. There the speaker band
is a large crop taken AROUND the face, which on a full-screen source means the
band is mostly more screen: measured on an Excel walkthrough, the output showed
the same spreadsheet twice, once whole and once enlarged.

What this needs instead is the inset's own rectangle, so the two bands can hold
genuinely different things — screen above, person below.

Finding it exactly is harder than it looks. The inset is not always a rectangle
(circles and clipped polygons are common), it has no reliable border, and on
gameplay the background moves as much as the person does, which rules out
temporal-variance tricks. What IS reliable is that the inset is anchored to a
corner and that a person detector fires inside it. So: locate the person, decide
which corner they are nearest, and grow a box from that corner until it covers
them with margin.
"""
import os

from ffmpeg_utils import blurred_backdrop

# Creator-over-gameplay layout, chosen per job in the dashboard (app.LAYOUT_ENV):
# STREAMER_LAYOUT gives the creator a third of the frame; STREAMER_HALF a bit
# over half (55/45): an even split cropped the game to 63% of its width, and a
# shorter game band is the only way to show more of it without bars (~70%).
STREAMER_HALF = os.environ.get("STREAMER_HALF", "0") == "1"
STREAMER = STREAMER_HALF or os.environ.get("STREAMER_LAYOUT", "0") == "1"
STREAMER_STRATEGY = "STREAMER_HALF" if STREAMER_HALF else "STREAMER"
STREAMER_RATIO = 0.55 if STREAMER_HALF else 1 / 3.0

CORNER_MARGIN = 0.20   # a subject this far from an edge (as a fraction of the
                       # frame) still counts as anchored to it

# An inset subject is SMALL and OFF-CENTRE; a presenter filling the shot is
# neither. Requiring the detection to actually touch two edges was tried first
# and rejected: YOLO returns an upper-body box that stops at the chest, so a
# webcam pinned to the right edge measured 18% clear of the bottom and got
# thrown out. Measured on four real clips, these two properties separate the
# cases where "touching a corner" did not.
MAX_SUBJECT_HEIGHT = 0.35   # fraction of frame height

# Horizontal offset from centre, as a fraction of frame width. HORIZONTAL
# specifically: a composited camera is pinned to the left or right side, while a
# talking head is centred left-to-right even when their face sits high in the
# shot. Accepting offset on either axis let four talking heads through, all of
# them with a face near the top edge. Measured on those nine candidates the two
# groups do not overlap: real insets sat 0.37-0.43 from centre, the talking
# heads 0.01-0.12.
MIN_OFFSET = 0.18

# How much bigger than the detected head/upper body the inset is assumed to be.
# A webcam frames head and shoulders, and detectors return the head or the upper
# body, so the box has to grow to reach the inset's real edges.
INSET_PADDING = float(os.environ.get("INSET_PADDING", "1.45"))

# Guard rails as a fraction of frame height. Below the floor there is nothing
# worth showing; above the ceiling it stopped being an inset and the layout
# should not be used at all.
MIN_INSET_HEIGHT = 0.10
MAX_INSET_HEIGHT = 0.38

# An inset is pinned to the same pixels for the whole recording; a presenter
# walks about. Spread of the detected centres, as a fraction of frame width,
# above which this is a person in a room rather than a composited camera.
# Measured on the two false positives this rule was written for: a real inset
# moved 3-11px across samples, a presenter 316px.
MAX_CENTRE_SPREAD = 0.05

# Room kept above the detection, as a fraction of its height (see inset_box).
FACE_HEADROOM = 0.35
BODY_HEADROOM = 0.10

# A webcam window frames head and shoulders: the face is about a third of its
# width. Used for overlays that float mid-screen, where inset_box's corner
# anchoring does not apply and pushed the crop up onto the ceiling, and to grow
# a face detection to the inset in a corner.
OVERLAY_FACE_WIDTHS = 3.0


def nearest_corner(box, frame_w, frame_h):
    """Which corner the subject sits in: (horizontal, vertical) as strings.

    Returns e.g. ("left", "bottom"). A subject in the middle of the frame is
    reported by its nearest edges anyway; callers use `is_cornered` to reject.
    """
    cx = box[0] + box[2] / 2.0
    cy = box[1] + box[3] / 2.0
    return ("left" if cx < frame_w / 2 else "right",
            "top" if cy < frame_h / 2 else "bottom")


def is_cornered(box, frame_w, frame_h, margin=CORNER_MARGIN):
    """True when the subject looks like a webcam inset rather than the shot.

    Small and off-centre, not "touches two edges": see MAX_SUBJECT_HEIGHT.

    This is a sanity filter, not the decision. Whether the video is a screen
    recording with a camera in it at all is answered upstream by layout_picker;
    a game character standing in a corner would pass this test, and is kept out
    by the fact that nobody asked for this layout on that video.
    """
    x, y, w, h = box
    if h > frame_h * MAX_SUBJECT_HEIGHT:
        return False

    cx = (x + w / 2.0) / frame_w
    off_centre = abs(cx - 0.5) >= MIN_OFFSET

    near_edge = (x <= frame_w * margin or (x + w) >= frame_w * (1 - margin)
                 or y <= frame_h * margin or (y + h) >= frame_h * (1 - margin))
    return off_centre and near_edge


INSET_ASPECT = 16 / 9.0


def _place(x, y, w, h, new_w, new_h, frame_w, frame_h, horizontal, vertical):
    """Top-left corner of a new_w x new_h box grown around the detection."""
    # Anchor: keep the edge the subject is already near, grow the other way.
    if horizontal == "left":
        new_x = max(0, min(x - (new_w - w) / 2.0, frame_w - new_w))
        if x <= frame_w * CORNER_MARGIN:
            new_x = 0
    else:
        new_x = max(0, min(x + w + (new_w - w) / 2.0 - new_w, frame_w - new_w))
        if (x + w) >= frame_w * (1 - CORNER_MARGIN):
            new_x = frame_w - new_w

    # Vertical growth is biased upwards: detectors return the head or the chest,
    # and a portrait needs headroom, not more torso. Splitting the growth evenly
    # cropped the top of the head off on real clips.
    grow = new_h - h
    if vertical == "top":
        new_y = max(0, min(y - grow * 0.6, frame_h - new_h))
        if y <= frame_h * CORNER_MARGIN:
            new_y = 0
    else:
        # Pin to the bottom edge: the inset is there, and the detection sits
        # somewhere inside it rather than at its top.
        new_y = frame_h - new_h
        if (y + h) < frame_h * (1 - CORNER_MARGIN):
            new_y = max(0, min(y - grow * 0.6, frame_h - new_h))
    return new_x, new_y


def inset_box(box, frame_w, frame_h, padding=None, face=False):
    """Estimated inset rectangle (x, y, w, h) around a detected subject.

    Grown from the corner the subject is anchored to, so the box hugs the same
    edges the inset does instead of floating around the face.

    The height comes from assuming a 16:9 inset rather than from scaling the
    detection, because the detection is often a torso: YOLO returned a 246x86
    box for a webcam whose real rectangle was about 325x180, and padding that
    shape upwards still cut the head off. Deriving the height from the width
    and pinning the result to the corner reaches the top of the inset instead.

    ``face`` says the detection is a face box, not YOLO's upper body. A face is
    a third of a webcam's width (OVERLAY_FACE_WIDTHS), not 1/1.45 of it: grown
    by the body padding, a 128px face on a 720p Excel walkthrough gave a
    181px box pinned to the bottom edge that started 41px below the top of
    the face, and the enlarged band showed a forehead-less face (17-oct-2026).
    """
    if padding is None:
        padding = OVERLAY_FACE_WIDTHS if face else INSET_PADDING
    x, y, w, h = box
    horizontal, vertical = nearest_corner(box, frame_w, frame_h)

    new_w = min(frame_w, w * padding)
    # A face box is square, so tripling its height too would make a portrait
    # crop; the 16:9 assumption alone sets the height.
    new_h = new_w / INSET_ASPECT if face else max(h * padding, new_w / INSET_ASPECT)
    new_h = min(frame_h, new_h)
    # Never start below the head. A face box stops at the brows, so the hair
    # needs about a third of its height on top; YOLO's box already starts at
    # the top of the head.
    top_limit = max(0.0, y - h * (FACE_HEADROOM if face else BODY_HEADROOM))

    new_x, new_y = _place(x, y, w, h, new_w, new_h, frame_w, frame_h,
                          horizontal, vertical)
    if new_y > top_limit:
        if new_y + new_h >= frame_h - 1:
            # Pinned to the bottom edge: grow upwards (and keep 16:9) rather
            # than slide off the edge the inset sits on.
            new_h = frame_h - top_limit
            new_w = min(frame_w, max(new_w, new_h * INSET_ASPECT))
            new_x, _ = _place(x, y, w, h, new_w, new_h, frame_w, frame_h,
                              horizontal, vertical)
        new_y = top_limit

    return (int(round(new_x)), int(round(new_y)),
            int(round(new_w)), int(round(new_h)))


def usable(box, frame_h, min_ratio=MIN_INSET_HEIGHT, max_ratio=MAX_INSET_HEIGHT):
    """Whether an inset of this size is worth building a layout around."""
    return min_ratio * frame_h <= box[3] <= max_ratio * frame_h


def detect(video_path, samples=10):
    """Median inset rectangle across sampled frames, or None.

    None means "no usable inset here", which callers must treat as "use another
    layout" rather than as an error.
    """
    found = _cornered_subjects(video_path, samples)
    if not found:
        return None
    frame_w, frame_h, subjects = found
    boxes = [inset_box(box, frame_w, frame_h, face=face) for box, face in subjects]
    if len(boxes) < max(3, samples // 3):
        return None
    return stable_box(boxes, frame_w, frame_h)


def subject(video_path, samples=10):
    """(median face or body box, is_face) of the person in the corner, or None.

    The streamer layout frames the person, not the estimated inset: inset_box
    is a guess at the window's edges that is good enough for a small band, but
    enlarged to a third of the frame its error cut the chin off (a face sat at
    the bottom of a box it was meant to be in the middle of).
    """
    import numpy as np

    found = _cornered_subjects(video_path, samples)
    if not found:
        return None
    _w, _h, subjects = found
    faces = [b for b, face in subjects if face]
    picked, is_face = (faces, True) if len(faces) * 2 >= len(subjects) else (
        [b for b, face in subjects if not face], False)
    if len(picked) < 3:
        return None
    return tuple(int(v) for v in np.median(np.array(picked, dtype=float), axis=0)), is_face


def _cornered_subjects(video_path, samples):
    """(frame_w, frame_h, [(raw detection box, is_face)]) for the sampled frames
    whose person sits in a corner, or None when the video cannot be read."""
    import cv2
    import main as m
    import screencast_layout

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if total <= 0 or not frame_w:
        cap.release()
        return None

    found = []
    try:
        for i in range(samples):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i * total / samples))
            ok, frame = cap.read()
            if not ok:
                continue
            # Faces first, body as fallback: a webcam inset is small, and on a
            # 1080p source the face inside it is often too few pixels for
            # BlazeFace even at full resolution, while YOLO still finds the
            # person.
            faces = screencast_layout.detect_faces_full_res(frame)
            if faces:
                box = max(faces, key=lambda c: c['score'])['box']
            else:
                box = m.detect_person_yolo(frame)
            if not box:
                continue
            if not is_cornered(box, frame_w, frame_h):
                continue
            found.append((tuple(box), bool(faces)))
    finally:
        cap.release()
    return frame_w, frame_h, found


def stable_box(boxes, frame_w, frame_h, min_agree=3):
    """Median of the inset boxes that agree with each other, or None."""
    import numpy as np

    arr = np.array(boxes, dtype=float)

    # Stability gate. Without it, a presenter standing in front of a screen and
    # an ordinary talking head both come back as "insets" and the layout puts a
    # zoom of someone's face under a copy of the same shot.
    #
    # Measured against the plain min-to-max range first, which was far too
    # brittle: one sample landing on a face elsewhere in the frame killed three
    # genuine insets. So cluster around the median instead and require most
    # detections to agree, which tolerates the odd stray without tolerating a
    # subject that actually moves.
    centres_x = arr[:, 0] + arr[:, 2] / 2.0
    centres_y = arr[:, 1] + arr[:, 3] / 2.0
    mid_x, mid_y = np.median(centres_x), np.median(centres_y)
    tolerance = frame_w * MAX_CENTRE_SPREAD
    close = ((np.abs(centres_x - mid_x) <= tolerance)
             & (np.abs(centres_y - mid_y) <= tolerance))
    if close.sum() < max(min_agree, 0.6 * len(boxes)):
        return None

    arr = arr[close]
    median = tuple(int(v) for v in np.median(arr, axis=0))
    if not usable(median, frame_h):
        return None
    return median


def overlay_box(box, frame_w, frame_h, widen=OVERLAY_FACE_WIDTHS):
    """A 16:9 box centred on a detected face (or upper body), clamped."""
    x, y, w, h = box
    new_w = min(frame_w, w * widen)
    new_h = min(frame_h, new_w / INSET_ASPECT)
    cx, cy = x + w / 2.0, y + h / 2.0
    new_x = max(0, min(cx - new_w / 2.0, frame_w - new_w))
    new_y = max(0, min(cy - new_h * 0.45, frame_h - new_h))
    return (int(round(new_x)), int(round(new_y)),
            int(round(new_w)), int(round(new_h)))


def detect_in_scene(video_path, start_f, end_f, samples=5):
    """A presenter window laid over the screen in this one scene, or None.

    ``detect`` is the clip-wide check and insists on a corner, because nothing
    upstream of it says the frame is a screen. Here the shot check already did
    (this runs only on scenes Gemini called "screen"), so a small face that
    stays put is the presenter's camera wherever it floats: a QuickTime or Loom
    window over a document sits mid-left, not in a corner, and the screen-only
    layout shrank both into a 1080px-wide strip (Ty Myers tutorial,
    6-oct-2026). What still rules a subject out: being big (that is the shot,
    not an overlay) or moving between samples.

    The caller only asks where the shot check said a live presenter camera is
    laid over the screen (presenter_cam). That gate is what keeps game
    characters, photos on slides and cover art out; the YOLO body fallback
    stays because BlazeFace misses the webcam face in about half the samples
    of a dim or small window (ticker_VUqnFqEHy2E), and without it a real
    presenter window is lost.
    """
    import cv2
    import numpy as np
    import main as m
    import screencast_layout

    if end_f - 1 < start_f:
        return None
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    boxes = []
    try:
        for f_idx in np.linspace(start_f, end_f - 1, samples):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(f_idx)))
            ok, frame = cap.read()
            if not ok:
                continue
            faces = screencast_layout.detect_faces_full_res(frame)
            if faces:
                box = max(faces, key=lambda c: c['score'])['box']
                widen = OVERLAY_FACE_WIDTHS
            else:
                box = m.detect_person_yolo(frame)
                widen = INSET_PADDING
            if not box or box[3] > frame_h * MAX_SUBJECT_HEIGHT:
                continue
            boxes.append(overlay_box(box, frame_w, frame_h, widen))
    finally:
        cap.release()
    need = samples // 2 + 1
    if len(boxes) < need:
        return None
    return stable_box(boxes, frame_w, frame_h, min_agree=need)


def _centre_inside(det, box, slack):
    cx = det[0] + det[2] / 2.0
    cy = det[1] + det[3] / 2.0
    x, y, w, h = box
    return (x - slack <= cx <= x + w + slack) and (y - slack <= cy <= y + h + slack)


def present_in_scene(video_path, box, start_f, end_f, samples=3):
    """Whether the webcam really sits in ``box`` during this scene.

    ``detect`` finds the box once per clip, from samples spread over every
    scene, and a clip cut from a tutorial mixes shots: the bubble is in the
    corner during the screen recording and gone in the editor shot next to it.
    Before this check every screen scene of a clip with an inset anywhere got
    the INSET layout, and on a scene without the camera the bottom band was an
    enlarged crop of a toolbar (measured on a Canva + QuickTime tutorial,
    6-oct-2026). A face or a person whose centre falls in the box in most
    samples is the answer.
    """
    import cv2
    import numpy as np
    import main as m
    import screencast_layout

    if end_f - 1 < start_f:
        return False
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return False
    slack = max(box[2], box[3]) * 0.1
    hits = 0
    try:
        for f_idx in np.linspace(start_f, end_f - 1, samples):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(f_idx)))
            ok, frame = cap.read()
            if not ok:
                continue
            dets = [c['box'] for c in screencast_layout.detect_faces_full_res(frame)]
            if not any(_centre_inside(d, box, slack) for d in dets):
                person = m.detect_person_yolo(frame)
                dets = [person] if person else []
            if any(_centre_inside(d, box, slack) for d in dets):
                hits += 1
    finally:
        cap.release()
    return hits * 2 > samples


MAX_CAMERA_RATIO = 0.40


def inset_filtergraph(orig_w, orig_h, out_w, out_h, box, camera_ratio=None):
    """Screen on top at full width, the webcam inset below.

    The screen keeps its whole width, which is the point: a game HUD or a
    desktop puts what matters at the edges. The inset is scaled up so the person
    reads at a size the source never gave them.

    The camera band takes its height from the INSET'S OWN aspect ratio rather
    than a fixed share of the frame. A fixed share was tried first and stretched
    every face sideways: a 16:9 inset forced into a 2:1 band is a 12% horizontal
    stretch, and it is immediately visible on a face.
    """
    box_w = max(2, box[2])
    box_h = max(2, box[3])

    if camera_ratio is not None:
        cam_h = int(out_h * camera_ratio)
    else:
        cam_h = int(round(out_w * box_h / float(box_w)))
    cam_h = min(cam_h, int(out_h * MAX_CAMERA_RATIO))
    cam_h -= cam_h % 2

    screen_h = int(round(out_w * orig_h / float(orig_w)))
    screen_h -= screen_h % 2
    screen_h = max(2, min(screen_h, out_h - cam_h - 2))

    # Widen (or heighten) the crop to the band's aspect so the scale below is
    # uniform. Clamped to the frame, so an inset hard against an edge simply
    # keeps whatever it can reach.
    target_aspect = out_w / float(cam_h)
    x, y, w, h = box
    if w / float(h) < target_aspect:
        want_w = min(orig_w, int(round(h * target_aspect)))
        x = int(round(x + w / 2.0 - want_w / 2.0))
        w = want_w
    else:
        want_h = min(orig_h, int(round(w / target_aspect)))
        y = int(round(y + h / 2.0 - want_h / 2.0))
        h = want_h
    x = max(0, min(x, orig_w - w))
    y = max(0, min(y, orig_h - h))

    w -= w % 2
    h -= h % 2
    x -= x % 2
    y -= y % 2

    filler_h = out_h - screen_h - cam_h

    return (
        f"[0:v]split=3[bga][sa][ca];"
        # Blurred backdrop so the leftover strip is not a black bar. Scaled by
        # HEIGHT: scaling a 16:9 source to 1080 wide gives 608 tall, and there
        # is no 1920-tall crop to take out of that.
        f"[bga]{blurred_backdrop(out_w, out_h, 14)}[bg];"
        f"[sa]scale={out_w}:{screen_h}[screen];"
        f"[ca]crop=w={w}:h={h}:x={x}:y={y},scale={out_w}:{cam_h}[cam];"
        f"[bg][screen]overlay=x=0:y={filler_h // 2}[withscreen];"
        f"[withscreen][cam]overlay=x=0:y={filler_h // 2 + screen_h},"
        f"setsar=1[v]"
    )


def _even(v, low=2):
    v = int(v)
    return max(low, v - v % 2)


def _webcam_fit(out_w, cam_h, rect):
    """(w, h) of the whole webcam scaled into the creator band: full width,
    or full height for a webcam taller than the band's shape."""
    rw, rh = _even(int(rect[2])), _even(int(rect[3]))
    fw, fh = out_w, _even(out_w * rh / float(rw))
    if fh > cam_h:
        fw, fh = _even(cam_h * rw / float(rh)), cam_h
    return fw, fh


def streamer_caption_seam(out_w, out_h, rect, camera_ratio):
    """Where the captions go on a streamer scene with a known webcam, as a
    fraction of the frame height: the middle of the blur under the webcam
    (the user's pick). None without a rect: the band edge (layout_ranges)."""
    if not rect:
        return None
    cam_h = _even(out_h * camera_ratio)
    _fw, fh = _webcam_fit(out_w, cam_h, rect)
    below_top = (cam_h - fh) // 4 * 2 + fh
    return round((below_top + cam_h) / 2.0 / out_h, 4)


def streamer_filtergraph(orig_w, orig_h, out_w, out_h, box, camera_ratio=1 / 3.0,
                         person=None, rect=None):
    """Creator on top, gameplay below, both filling their band.

    The opposite stack to inset_filtergraph, for stream clips where the person
    is the hook. ``camera_ratio`` is the creator band's share of the height
    (1/3 or 0.55, picked per job). ``person`` is subject()'s (box, is_face):
    the creator crop is centred on it, a face taking a third of the band's
    width. Without it the crop is the largest band-shaped piece of the inset.
    The game crop is centred but pushed clear of the webcam, so the creator
    does not show up a second time in the bottom band. ``rect`` is the webcam
    window's real edges (webcam_rect): when known, the band shows the whole
    webcam over a blurred copy of itself and the game keeps clear of exactly
    it.
    """
    cam_h = _even(out_h * camera_ratio)
    game_h = out_h - cam_h
    aspect = out_w / float(cam_h)

    bx, by, bw, bh = (int(v) for v in box)
    bw, bh = max(2, bw), max(2, bh)
    cam_left, cam_right = bx, bx + bw   # what the game crop must not include
    if person:
        (px, py, pw, ph), is_face = person
        cw = pw * (OVERLAY_FACE_WIDTHS if is_face else INSET_PADDING)
        ch = cw / aspect
        # The webcam's width, estimated before the cap below narrows the crop:
        # the game crop keeps clear of the window, not of what the band shows.
        cam_left = min(cam_left, px + pw / 2.0 - cw / 2.0)
        cam_right = max(cam_right, px + pw / 2.0 + cw / 2.0)
        # A tall band (55/45) would reach past the webcam's bottom edge into the
        # stream's overlays (a view counter, on a real stream). A webcam is
        # about 2.5 faces, or 1.25 YOLO head-and-chest boxes, tall: cap there
        # and narrow the crop to keep the band's shape.
        cap = orig_h if rect else min(orig_h, pw * (2.5 if is_face else 1.25))
        if ch > cap:
            cw, ch = cap * aspect, cap
        mid_x, mid_y = px + pw / 2.0, py + ph / 2.0
        cx = mid_x - cw / 2.0
        # YOLO's box is head and chest, so the person's middle sits lower.
        cy = mid_y - ch * (0.45 if is_face else 0.4)
    else:
        # The largest band-shaped crop that fits in the inset box.
        cw, ch = (bh * aspect, bh) if bw / float(bh) > aspect else (bw, bw / aspect)
        cx, cy = bx + (bw - cw) / 2.0, by + (bh - ch) / 2.0
    if rect:
        # Shrink to fit the window (keeping the band's shape), then slide in.
        rx, ry, rw, rh = (int(v) for v in rect)
        if cw > rw:
            cw, ch = rw, rw / aspect
        if ch > rh:
            cw, ch = rh * aspect, rh
        cw, ch = _even(cw), _even(ch)
        cx = max(rx, min(cx, rx + rw - cw))
        cy = max(ry, min(cy, ry + rh - ch))
        # Even offsets, rounded INTO the window.
        cx, cy = int(cx) + int(cx) % 2, int(cy) + int(cy) % 2
        while cx + cw > rx + rw:
            cw -= 2
        while cy + ch > ry + rh:
            ch -= 2
        cam_left, cam_right = rx - orig_w * 0.01, rx + rw + orig_w * 0.01
    else:
        cw, ch = _even(min(cw, orig_w)), _even(min(ch, orig_h))
        cx = _even(max(0, min(cx, orig_w - cw)), 0)
        cy = _even(max(0, min(cy, orig_h - ch)), 0)
        # Both boxes are estimates of the window; keep a margin past the wider
        # one (a webcam edge leaked into the game band on a real stream).
        margin = orig_w * 0.05
        cam_left = min(cam_left, cx) - margin
        cam_right = max(cam_right, cx + cw) + margin

    # Gameplay: full height of the source, band-shaped, centred, then shifted
    # clear of the webcam if the centred crop would include part of it.
    gw = _even(min(orig_w, orig_h * out_w / float(game_h)))
    gh = _even(min(orig_h, gw * game_h / float(out_w)))
    gx = (orig_w - gw) / 2.0
    if (cam_left + cam_right) / 2.0 > orig_w / 2.0:   # webcam on the right
        gx = min(gx, cam_left - gw)
    else:                                              # webcam on the left
        gx = max(gx, cam_right)
    gx = _even(max(0, min(gx, orig_w - gw)), 0)
    gy = _even((orig_h - gh) / 2.0, 0)

    if rect:
        # The whole webcam, full width, over a blurred copy of itself: the
        # creator stays in when he stands up or walks to the side, and a guest
        # at the edge of the webcam shows too (the user picked this over a
        # tighter crop that follows the person).
        rx, ry, rw, rh = (int(v) for v in rect)
        rw, rh = _even(rw), _even(rh)
        fw, fh = _webcam_fit(out_w, cam_h, rect)
        return (
            f"[0:v]split=3[bga][fga][ga];"
            f"[bga]crop=w={rw}:h={rh}:x={rx}:y={ry},{blurred_backdrop(out_w, cam_h, 30)}[bg];"
            f"[fga]crop=w={rw}:h={rh}:x={rx}:y={ry},scale={fw}:{fh}[fg];"
            f"[bg][fg]overlay=x={(out_w - fw) // 4 * 2}:y={(cam_h - fh) // 4 * 2}[cam];"
            f"[ga]crop=w={gw}:h={gh}:x={gx}:y={gy},scale={out_w}:{game_h}[game];"
            f"[cam][game]vstack=inputs=2,setsar=1[v]"
        )
    return (
        f"[0:v]split=2[ca][ga];"
        f"[ca]crop=w={cw}:h={ch}:x={cx}:y={cy},scale={out_w}:{cam_h}[cam];"
        f"[ga]crop=w={gw}:h={gh}:x={gx}:y={gy},scale={out_w}:{game_h}[game];"
        f"[cam][game]vstack=inputs=2,setsar=1[v]"
    )


# --------------------------------------------------------------------------- #
# The webcam's real rectangle, found once per stream (streamer layout)
# --------------------------------------------------------------------------- #
# Estimating the window from the person's size failed on a real stream: the
# same webcam measured differently clip to clip, and the crop reached into the
# view counter under it. The window itself is the one thing on screen whose
# border never moves while the game under it does, so the median of frames
# spread over the stream keeps that border sharp and smears everything else.
EDGE_SAMPLES = 16
EDGE_SEARCH = 0.45      # how far from the person to look for a border (frame share)
LOCK_FILE = "streamer_webcam.json"


def _gray_frames(video_path, samples, start_f=0, end_f=None):
    """Grey frames (float32) spread evenly over [start_f, end_f)."""
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    end_f = total if end_f is None else min(end_f, total)
    out = []
    try:
        if end_f - 1 < start_f:
            return []
        for f_idx in np.linspace(start_f, end_f - 1, samples):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(f_idx)))
            ok, frame = cap.read()
            if ok:
                out.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype("float32"))
    finally:
        cap.release()
    return out


def _strongest_edge(profile, lo, hi, near_end=False, ok=None):
    """Index of the border line in ``profile`` within [lo, hi), or None. A
    border is a straight line, so its median contrast across the band stands
    well above the image's own edges there.

    Of the lines at least half as strong as the strongest, the one nearest
    the person wins (``near_end``: the person sits at ``hi``, not ``lo``):
    the border is the first strong line going out from the person, and the
    strongest alone was the overlay's bars at the screen's edges. Lines with
    gameplay moving on their far side (``ok(index)``) are preferred; when
    none has (a static view counter right under the webcam), the nearest
    strong line still wins."""
    import numpy as np

    lo, hi = max(0, int(lo)), min(len(profile), int(hi))
    if hi - lo < 3:
        return None
    seg = profile[lo:hi]
    lines = [lo + int(i) for i in np.flatnonzero(seg >= max(4.0, 4.0 * float(np.median(seg))))]
    if not lines:
        return None
    peak = max(profile[i] for i in lines)
    strong = [i for i in lines if profile[i] >= peak * 0.5]
    moving = [i for i in strong if ok(i)] if ok else []
    pick = moving or strong
    return pick[-1] if near_end else pick[0]


def webcam_rect(frames, person):
    """``(x, y, w, h)`` of the webcam window around ``person`` (a face or body
    box inside it), from grey ``frames`` spread over the stream, or None.

    A side with no border found runs to the frame edge: an inset pinned to
    the edge of the picture has no line there.
    """
    import numpy as np

    if len(frames) < 3 or not person:
        return None
    stack = np.stack(frames)
    med = np.median(stack, axis=0)
    # How much each pixel changes over the stream: gameplay all the time, the
    # webcam's room hardly. A border has gameplay on its outer side only.
    moving = np.std(stack, axis=0)
    h, w = med.shape
    px, py, pw, ph = (int(v) for v in person)
    cx = px + pw / 2.0
    half = max(8, int(pw * 0.6))
    x0, x1 = max(0, int(cx - half)), min(w, int(cx + half))
    rows = np.median(np.abs(np.diff(med[:, x0:x1], axis=0)), axis=1)
    row_move = moving[:, x0:x1].mean(axis=1)

    def border(profile, i, outside_before):
        a = profile[max(0, i - 7):i + 1].mean()            # before the line
        b = profile[i + 1:i + 9].mean()                     # after it
        out, inside = (a, b) if outside_before else (b, a)
        return out > 1.15 * inside + 0.5      # real streams: 1.25x to 1.9x

    # Near the person: a webcam is a few faces (or body boxes) tall, and
    # searching half the screen reached the overlay's bars (one stream) and
    # the view counter's bottom (another).
    reach_y = int(min(h * EDGE_SEARCH, max(2.5 * ph, 0.2 * h)))
    top_i = _strongest_edge(rows, py - reach_y, py, near_end=True,
                            ok=lambda i: border(row_move, i, True))
    bot_i = _strongest_edge(rows, py + ph, py + ph + reach_y,
                            ok=lambda i: border(row_move, i, False))
    top = 0 if top_i is None else top_i + 1
    bottom = h if bot_i is None else bot_i + 1
    if bottom - top < ph:
        return None
    cols = np.median(np.abs(np.diff(med[top:bottom, :], axis=1)), axis=0)
    col_move = moving[top:bottom, :].mean(axis=0)
    reach_x = int(w * EDGE_SEARCH)
    left_i = _strongest_edge(cols, cx - reach_x, px, near_end=True,
                             ok=lambda i: border(col_move, i, True))
    right_i = _strongest_edge(cols, px + pw, cx + reach_x,
                              ok=lambda i: border(col_move, i, False))
    left = 0 if left_i is None else left_i + 1
    right = w if right_i is None else right_i + 1
    if right - left < pw:
        return None
    # A webcam is an inset; a "window" over half the screen is something else.
    if right - left > w * 0.5 or bottom - top > h * 0.7:
        return None
    return (left, top, right - left, bottom - top)


def lock_webcam(video_path, out_dir):
    """Find the webcam once on the whole stream and write it to ``out_dir``
    as LOCK_FILE, for every clip of the job (reframe reads it with
    ``read_lock``). A clip is a minute of the stream; on a dark stretch the
    face detectors miss the person and the clip used to lose the layout.
    Returns the lock, or None when there is no webcam to lock."""
    import json

    box = detect(video_path, samples=12)
    if not box:
        return None
    person = subject(video_path, samples=12)
    rect = webcam_rect(_gray_frames(video_path, EDGE_SAMPLES), person[0]) if person else None
    lock = {"box": list(box), "person": list(person[0]) if person else None,
            "is_face": bool(person[1]) if person else False,
            "rect": list(rect) if rect else None}
    try:
        with open(os.path.join(out_dir, LOCK_FILE), "w") as f:
            json.dump(lock, f)
    except OSError:
        pass
    return lock


def read_lock(clip_path):
    """The job's webcam lock next to ``clip_path``, validated as numbers (the
    job directory may have been written by another machine), or None."""
    import json

    try:
        with open(os.path.join(os.path.dirname(clip_path), LOCK_FILE)) as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None

    def _box(v):
        try:
            x, y, w, h = (int(float(n)) for n in v)
        except (TypeError, ValueError):
            return None
        return (x, y, w, h) if w > 1 and h > 1 and x >= 0 and y >= 0 else None

    if not isinstance(data, dict):
        return None
    box = _box(data.get("box"))
    if not box:
        return None
    person = _box(data.get("person"))
    return {"box": box, "person": (person, bool(data.get("is_face"))) if person else None,
            "rect": _box(data.get("rect"))}


def rect_present(frames, rect):
    """Whether the webcam window's border shows in most of these grey frames:
    the scene check for a locked rectangle, which unlike a face does not need
    the room to be lit."""
    import numpy as np

    x, y, w, h = rect
    hits = 0
    for f in frames:
        fh, fw = f.shape
        band = f[:, x:min(fw, x + w)]
        best = 0.0
        for edge in (y, y + h):          # top and bottom borders
            if edge <= 1 or edge >= fh - 1:
                continue
            line = float(np.median(np.abs(band[edge] - band[edge - 1])))
            near = np.median(np.abs(np.diff(band[max(0, edge - 12):min(fh, edge + 12)], axis=0)), axis=1)
            best = max(best, line / max(1.0, float(np.median(near))))
        hits += best >= 3.0
    return hits * 2 > len(frames) if frames else False
