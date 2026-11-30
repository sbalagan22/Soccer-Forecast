"""Turn one half's SoccerTrack GSR file into a compact track file for the replay page.

    python web/tracks.py <gsr_half.json> <half> <out_prefix>

Writes <out_prefix>.json (sizes, roster, camera) and <out_prefix>.bin: little-endian int16 shaped
[frame][player][foot_x, foot_y, pitch_x_dm, pitch_y_dm]. MISSING where a player has no position that frame.
Frame k is the video's frame k (0-based). Pitch positions are not flipped, so they match the camera view.
Feet are the smoothed pitch positions seen through the camera fitted in camera.py, not the GSR image
boxes (those miss players on this panorama). Display only: no model reads these.
"""
import json
import sys
from pathlib import Path

import ijson
import numpy as np

import camera

MISSING = -32768
SMOOTH_FRAMES = 11  # GSR pitch positions are snapped to a ~1 m grid; a centred mean over 0.44 s hides the steps
# Same as data_prep: A is the left side in the 1st half, and sides swap at half time.
TEAM = {(1, "left"): "A", (1, "right"): "B", (2, "left"): "B", (2, "right"): "A"}


def smooth(a):
    """Centred mean over SMOOTH_FRAMES along axis 0, skipping NaN. Frames that were NaN stay NaN."""
    ok = ~np.isnan(a)
    zero = np.zeros((1,) + a.shape[1:])
    total = np.cumsum(np.concatenate([zero, np.where(ok, a, 0)]), 0)
    count = np.cumsum(np.concatenate([zero, ok]), 0)
    i = np.arange(len(a))
    lo, hi = np.clip(i - SMOOTH_FRAMES // 2, 0, len(a)), np.clip(i + SMOOTH_FRAMES // 2 + 1, 0, len(a))
    return np.where(ok, (total[hi] - total[lo]) / np.maximum(count[hi] - count[lo], 1), np.nan)


def convert(path, half):
    with open(path, "rb") as f:
        info = next(ijson.items(f, "info"))
    with open(path, "rb") as f:
        image = next(ijson.items(f, "images.item"))
    with open(path, "rb") as f:
        pitch = next(a for a in ijson.items(f, "annotations.item", use_float=True) if a.get("supercategory") == "pitch")
    width, height = int(image["width"]), int(image["height"])
    cam, fit_error = camera.fit(pitch, width, height)
    n = int(info["seq_length"])
    roster, rows = [], {}
    with open(path, "rb") as f:
        for a in ijson.items(f, "annotations.item", use_float=True):
            if a.get("supercategory") != "object":
                continue
            att, tid = a["attributes"], a["track_id"]
            team = TEAM[(half, att["team"])]
            if tid not in rows:
                rows[tid] = np.full((n, 2), np.nan)
                roster.append({"track_id": tid, "player_id": att["player_id"], "jersey": att.get("jersey", ""),
                               "role": att["role"], "team": team})
            elif next(p for p in roster if p["track_id"] == tid)["team"] != team:
                sys.exit(f"tracks: track {tid} changes side within half {half}")
            p = a["bbox_pitch"]
            rows[tid][int(a["image_id"][-6:]) - 1] = (p["x_bottom_middle"], p["y_bottom_middle"])
    pos = smooth(np.stack([rows[p["track_id"]] for p in roster], axis=1))  # [frame][player][x, y] metres
    u, v = camera.project(cam, pos[..., 0], pos[..., 1])
    data = np.stack([u, v, pos[..., 0] * 10, pos[..., 1] * 10], -1)
    data = np.where(np.isnan(data), MISSING, np.round(data)).astype("<i2")
    meta = {"schema_version": 1, "half": half, "fps": int(info["frame_rate"]), "frames": n,
            "width": width, "height": height, "missing": MISSING,
            "fields": ["foot_x", "foot_y", "pitch_x_dm", "pitch_y_dm"], "smooth_frames": SMOOTH_FRAMES,
            "camera": [round(float(c), 6) for c in cam], "camera_fit": fit_error, "players": roster}
    return meta, data


def main(src, half, out):
    meta, data = convert(src, int(half))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".bin").write_bytes(data.tobytes())
    out.with_suffix(".json").write_text(json.dumps(meta))
    print(f"tracks: {meta['frames']} frames x {len(meta['players'])} players -> {out}.bin/.json")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("usage: python web/tracks.py <gsr_half.json> <half> <out_prefix>")
    main(*sys.argv[1:])
