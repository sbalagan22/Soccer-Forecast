"""web/tracks.py: GSR half file -> compact track file for the replay page. Fake inputs only."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from data_prep.__main__ import TEAM

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "web"))
sys.path.insert(0, str(ROOT / "tests"))
import camera  # noqa: E402
import tracks  # noqa: E402
from test_web_camera import TRUE, pitch_record  # noqa: E402


def obj(frame, track, jersey, team, role, img, pitch):
    x, y, w, h = img
    return {"id": f"{frame}{track}", "image_id": f"39010{frame:05d}", "track_id": track, "supercategory": "object",
            "attributes": {"role": role, "jersey": jersey, "team": team, "player_id": 1000 + track},
            "bbox_image": {"x": x, "y": y, "w": w, "h": h},
            "bbox_pitch": {"x_bottom_middle": pitch[0], "y_bottom_middle": pitch[1]}}


def gsr(annotations, frames=3):
    return {"info": {"frame_rate": 25, "seq_length": frames},
            "images": [{"image_id": f"39010{i:05d}", "width": 3840, "height": 1906} for i in range(1, frames + 1)],
            "annotations": [{"image_id": "3901000001", **pitch_record()}, *annotations]}


def convert(tmp_path, data, half):
    src, out = tmp_path / "gsr.json", tmp_path / "tracks"
    src.write_text(json.dumps(data))
    r = subprocess.run([sys.executable, str(ROOT / "web" / "tracks.py"), str(src), str(half), str(out)],
                       capture_output=True, text=True)
    return r, out


def test_team_mapping_matches_data_prep():
    assert tracks.TEAM == TEAM


def feet(x, y):
    u, v = camera.project(TRUE, [x], [y])
    return [round(u[0]), round(v[0])]


def test_converts_feet_pitch_roster_and_missing_frames(tmp_path):
    data = gsr([
        obj(1, 7, "23", "right", "player", (100, 200, 28, 32), (10.04, -3.36)),
        obj(1, 3, "1", "left", "goalkeeper", (50, 60, 27, 31), (-50.4, 0.0)),
        obj(3, 7, "23", "right", "player", (110, 210, 28, 32), (11.0, -3.0)),  # nobody in frame 2, keeper only in frame 1
    ])
    r, out = convert(tmp_path, data, half=1)
    assert r.returncode == 0, r.stderr
    meta = json.loads(out.with_suffix(".json").read_text())
    assert (meta["half"], meta["fps"], meta["frames"], meta["width"], meta["height"]) == (1, 25, 3, 3840, 1906)
    assert [(p["track_id"], p["jersey"], p["team"], p["role"]) for p in meta["players"]] == [
        (7, "23", "B", "player"), (3, "1", "A", "goalkeeper")]  # 1st half: right is B, left is A
    assert meta["camera_fit"]["dropped"] == 0
    arr = np.frombuffer(out.with_suffix(".bin").read_bytes(), dtype="<i2").reshape(3, 2, 4)
    # Track 7 is seen in frames 1 and 3, both inside each other's smoothing window: both become the mean.
    mean = (10.52, -3.18)
    for f in (0, 2):
        assert list(arr[f, 0, 2:]) == [105, -32]  # pitch in decimetres
        assert np.abs(arr[f, 0, :2] - feet(*mean)).max() <= 1  # foot = fitted camera's view of that point
    assert list(arr[0, 1, 2:]) == [-504, 0] and np.abs(arr[0, 1, :2] - feet(-50.4, 0.0)).max() <= 1
    assert (arr[1] == tracks.MISSING).all()  # frame 2: nobody, even after smoothing
    assert (arr[2, 1] == tracks.MISSING).all()


def test_smoothing_is_a_centred_mean_that_skips_gaps():
    a = np.full((20, 1, 1), np.nan)
    a[:10, 0, 0], a[12:, 0, 0] = 0.0, 1.0
    s = tracks.smooth(a)[:, 0, 0]
    assert tracks.SMOOTH_FRAMES == 11
    assert s[0] == 0.0 and s[19] == 1.0
    assert np.isnan(s[10]) and np.isnan(s[11])  # gaps stay gaps
    assert s[9] == pytest.approx(3 / 9)  # window 4-14: six 0s (4-9), the gap, three 1s (12-14)


def test_second_half_maps_left_to_b(tmp_path):
    r, out = convert(tmp_path, gsr([obj(1, 1, "9", "left", "player", (0, 0, 2, 2), (0, 0))], frames=1), half=2)
    assert r.returncode == 0, r.stderr
    assert json.loads(out.with_suffix(".json").read_text())["players"][0]["team"] == "B"


def test_a_player_changing_side_within_a_half_is_rejected(tmp_path):
    data = gsr([obj(1, 1, "9", "left", "player", (0, 0, 2, 2), (0, 0)),
                obj(2, 1, "9", "right", "player", (0, 0, 2, 2), (0, 0))])
    r, _ = convert(tmp_path, data, half=1)
    assert r.returncode != 0 and "changes side" in r.stderr
