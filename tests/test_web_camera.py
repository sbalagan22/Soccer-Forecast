"""web/camera.py: fit the panorama camera from pitch-line clicks. Synthetic clicks from a known camera."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "web"))
import camera  # noqa: E402

W, H = 3840, 1906
TRUE = np.array([0.0, 41.0, 7.5, 0.43, 0.06, -0.01, 1234.0, 1930.0, 970.0])  # close to the match's fitted camera


def pitch_record(cam=TRUE):
    """GSR-style pitch record: a few clicked points on each ground line, in image fractions."""
    lines = {}
    for name, (kind, a, b) in camera.segments().items():
        ts = (0.15, 0.5, 0.85) if kind == "line" else (-2.5, -1.0, 0.5, 2.0)
        pts = {"circle": np.array([kind == "circle"] * len(ts)), "a": np.array([a] * len(ts), float),
               "b": np.array([b if kind == "line" else (b, 0)] * len(ts), float)}
        u, v = camera.project(cam, *camera.on_line(pts, np.array(ts)))
        lines[name] = [{"x": float(x / W), "y": float(y / H)} for x, y in zip(u, v)]
    lines["Goal left crossbar"] = [{"x": 0.2, "y": 0.45}]  # off the ground plane: must be ignored
    return {"supercategory": "pitch", "lines": lines}


def grid():
    x, y = np.meshgrid(np.linspace(-52.5, 52.5, 15), np.linspace(-34, 34, 9))
    return x.ravel(), y.ravel()


def test_projection_puts_the_far_touchline_above_the_near_one():
    _, far = camera.project(TRUE, [0.0], [-34.0])
    _, near = camera.project(TRUE, [0.0], [34.0])
    assert far[0] < near[0]


def test_fit_recovers_a_known_camera():
    cam, err = camera.fit(pitch_record(), W, H)
    assert err["dropped"] == 0 and err["max_px"] < 0.5
    du, dv = np.subtract(camera.project(cam, *grid()), camera.project(TRUE, *grid()))
    assert np.hypot(du, dv).max() < 1.0  # pixels, anywhere on the pitch


def test_a_misplaced_click_is_dropped():
    rec = pitch_record()
    rec["lines"]["Middle line"][1] = {"x": rec["lines"]["Middle line"][1]["x"] + 0.03, "y": 0.4}  # ~115 px off
    cam, err = camera.fit(rec, W, H)
    assert err["dropped"] == 1
    du, dv = np.subtract(camera.project(cam, *grid()), camera.project(TRUE, *grid()))
    assert np.hypot(du, dv).max() < 1.0
