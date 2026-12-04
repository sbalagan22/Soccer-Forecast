"""Where a pitch point appears in the panorama video. Display only: no model reads this.

The GSR boxes (bbox_image) miss players by up to ~150 px on this curved panorama (seen on match 117092's
kickoff frames). Instead, fit one camera to the pitch-line points clicked in the GSR file's "pitch" record:
a single viewpoint with an equirectangular projection. Every clicked point must land on its named pitch
line; how far along the line is free. Fitted with plain numpy (Levenberg-Marquardt).
"""
import numpy as np

# Pitch model used by the GSR positions: 105 x 68 m, centre (0, 0), y = -34 is the far touchline.
HX, HY = 52.5, 34.0
BIG_X, BIG_Y, SMALL_X, SMALL_Y, CIRCLE_R, SPOT_X = 36.0, 20.16, 47.0, 9.16, 9.15, 41.5
DROP_PX = 20  # the worst click is dropped as a mistake and the fit rerun until all are this close


def segments():
    """GSR line name -> ("line", a, b) or ("circle", centre, radius)."""
    s = {"Side line top": ("line", (-HX, -HY), (HX, -HY)), "Side line bottom": ("line", (-HX, HY), (HX, HY)),
         "Side line left": ("line", (-HX, -HY), (-HX, HY)), "Side line right": ("line", (HX, -HY), (HX, HY)),
         "Middle line": ("line", (0, -HY), (0, HY)), "Circle central": ("circle", (0, 0), CIRCLE_R)}
    for side, sx in (("left", -1), ("right", 1)):
        for name, dx, dy in (("Big rect.", HX - BIG_X, BIG_Y), ("Small rect.", HX - SMALL_X, SMALL_Y)):
            inner = sx * (HX - dx)
            s[f"{name} {side} top"] = ("line", (sx * HX, -dy), (inner, -dy))
            s[f"{name} {side} main"] = ("line", (inner, -dy), (inner, dy))
            s[f"{name} {side} bottom"] = ("line", (sx * HX, dy), (inner, dy))
        s[f"Circle {side}"] = ("circle", (sx * SPOT_X, 0), CIRCLE_R)
    return s  # goal posts and crossbar are off the ground plane, so they are not used


def rotation(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


# Camera axes before rotation: right = +x, down = -z (up is +z), forward = -y (towards the far touchline).
BASE = np.array([[1.0, 0, 0], [0, 0, -1], [0, -1, 0]])


def project(cam, x, y):
    """cam: [cx, cy, cz, w1, w2, w3, f, cu, cv]: camera position (m), rotation vector, focal length and centre (px).
    Pitch (x, y) in metres on the ground -> pixel (u, v)."""
    cx, cy, cz, w1, w2, w3, f, cu, cv = cam
    axes = BASE @ rotation(np.array([w1, w2, w3])).T
    d = np.stack([np.asarray(x, float) - cx, np.asarray(y, float) - cy, np.full(np.shape(x), -cz)], -1)
    xc, yc, zc = d @ axes[0], d @ axes[1], d @ axes[2]
    th = np.arctan2(xc, zc)
    return cu + f * th, cv + f * np.arctan2(yc, np.hypot(xc, zc))


def clicks(pitch_record, width, height):
    """Every clicked point on a known ground line, as arrays: circle flag, a, b (or centre, radius), u, v."""
    segs = segments()
    rows = [(segs[name], q["x"] * width, q["y"] * height)
            for name, pts in pitch_record["lines"].items() if name in segs for q in pts]
    circle = np.array([seg[0] == "circle" for seg, _, _ in rows])
    a = np.array([seg[1] for seg, _, _ in rows], float)
    b = np.array([seg[2] if seg[0] == "line" else (seg[2], 0) for seg, _, _ in rows], float)
    return {"circle": circle, "a": a, "b": b, "u": np.array([r[1] for r in rows]), "v": np.array([r[2] for r in rows])}


def take(pts, keep):
    return {k: v[keep] for k, v in pts.items()}


def on_line(pts, t):
    """Pitch point at position t along each click's line (fraction of the segment, or angle on the circle)."""
    a, b, c = pts["a"], pts["b"], pts["circle"]
    x = np.where(c, a[:, 0] + b[:, 0] * np.cos(t), a[:, 0] + t * (b[:, 0] - a[:, 0]))
    y = np.where(c, a[:, 1] + b[:, 0] * np.sin(t), a[:, 1] + t * (b[:, 1] - a[:, 1]))
    return x, y


def residuals(cam, t, pts):
    pu, pv = project(cam, *on_line(pts, t))
    return np.stack([pu - pts["u"], pv - pts["v"]], 1).ravel()


def nearest_t(cam, pts):
    n = len(pts["u"])
    line, circle = np.linspace(0, 1, 101), np.linspace(-np.pi, np.pi, 101)
    grid = np.where(pts["circle"][:, None], circle[None, :], line[None, :])  # (n, 101)
    rep = {k: np.repeat(v, 101, axis=0) for k, v in pts.items()}
    pu, pv = project(cam, *on_line(rep, grid.ravel()))
    d = np.hypot(pu - rep["u"], pv - rep["v"]).reshape(n, 101)
    return grid[np.arange(n), d.argmin(1)]


def levenberg_marquardt(cam, t, pts, iters=200):
    """Jointly fit the camera and each click's position along its line. Each t moves only its own two residuals."""
    def f(c, t):
        return residuals(c, t, pts)
    r = f(cam, t)
    cost, lam, n = r @ r, 1e-3, len(t)
    for _ in range(iters):
        J = np.zeros((2 * n, len(cam) + n))
        for j in range(len(cam)):
            h = 1e-6 * max(1.0, abs(cam[j]))
            c = cam.copy()
            c[j] += h
            J[:, j] = (f(c, t) - r) / h
        dt = (f(cam, t + 1e-6) - r).reshape(n, 2) / 1e-6
        J[2 * np.arange(n), len(cam) + np.arange(n)] = dt[:, 0]
        J[2 * np.arange(n) + 1, len(cam) + np.arange(n)] = dt[:, 1]
        A, g = J.T @ J, J.T @ r
        while True:
            step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), -g)
            c2, t2 = cam + step[:len(cam)], t + step[len(cam):]
            r2 = f(c2, t2)
            if r2 @ r2 < cost:
                cam, t, r, lam = c2, t2, r2, lam / 3
                break
            lam *= 5
            if lam > 1e10:
                return cam, r
        if cost - r @ r < 1e-10 * cost:
            break
        cost = r @ r
    return cam, r


def fit_once(pts, starts):
    best = None
    for cam0 in starts:
        cam, r = levenberg_marquardt(cam0, nearest_t(cam0, pts), pts)
        if best is None or r @ r < best[1] @ best[1]:
            best = (cam, r)
    return best


def fit(pitch_record, width, height):
    """Returns (cam, error) where error describes how far the clicks are from their projected lines."""
    pts = clicks(pitch_record, width, height)
    starts = [np.array([0, cy, cz, 0.4, 0, 0, f, width / 2, height / 2])  # tilted down at the pitch
              for cy in (45, 70) for cz in (10, 25) for f in (width / 4, width / 3)]
    clicks_in, dropped = len(pts["u"]), 0
    cam, r = fit_once(pts, starts)
    while True:
        dist = np.hypot(r[0::2], r[1::2])
        if dist.max() <= DROP_PX:
            break
        pts, dropped = take(pts, np.arange(len(dist)) != dist.argmax()), dropped + 1  # worst click only, then refit
        cam, r = fit_once(pts, [cam])
    return cam, {"clicks": clicks_in, "dropped": dropped,
                 "median_px": round(float(np.median(dist)), 1), "max_px": round(float(dist.max()), 1)}
