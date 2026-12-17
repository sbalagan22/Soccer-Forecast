import assert from "node:assert/strict";
import { test } from "node:test";

import { frameAt, projector, spotsAt, type TrackMeta, type Tracks } from "./tracks.ts";

const MISSING = -32768;
const meta: TrackMeta = {
  schema_version: 1, half: 2, fps: 25, frames: 3, width: 3840, height: 1906, missing: MISSING, camera: [],
  players: [
    { track_id: 7, player_id: 1007, jersey: "23", role: "player", team: "B" },
    { track_id: 3, player_id: 1003, jersey: "1", role: "goalkeeper", team: "A" },
  ],
};
// [frame][player][foot_x, foot_y, pitch_x_dm, pitch_y_dm]
const tracks: Tracks = {
  meta,
  data: Int16Array.from([
    100, 200, 105, -32, MISSING, MISSING, MISSING, MISSING,
    MISSING, MISSING, MISSING, MISSING, MISSING, MISSING, MISSING, MISSING,
    110, 210, 105, -32, 64, 91, -504, 0,
  ]),
};

test("frameAt rounds event time to the nearest frame and is -1 outside the half", () => {
  assert.equal(frameAt(meta, 0), 0);
  assert.equal(frameAt(meta, 19), 0); // 0.475 frames
  assert.equal(frameAt(meta, 21), 1);
  assert.equal(frameAt(meta, 80), 2);
  assert.equal(frameAt(meta, 100), -1); // frame 3 does not exist
  assert.equal(frameAt(meta, -40), -1);
});

test("spotsAt skips players with no position and converts decimetres to metres", () => {
  assert.deepEqual(spotsAt(tracks, 0).map((s) => [s.player.track_id, s.footX, s.footY, s.x, s.y]), [[7, 100, 200, 10.5, -3.2]]);
  assert.deepEqual(spotsAt(tracks, 1), []);
  assert.deepEqual(spotsAt(tracks, 2).map((s) => [s.player.jersey, s.x]), [["23", 10.5], ["1", -50.4]]);
  assert.deepEqual(spotsAt(tracks, -1), []);
});

test("projector matches web/camera.py on match 117092's camera", () => {
  const cam = [-0.055104, 40.924002, 7.458708, 0.429074, 0.057318, -0.005719, 1234.06032, 1931.631051, 968.795923];
  const project = projector(cam);
  // From: python -c "import camera; camera.project(cam, [x], [y])" in web/
  const expected: [number, number, number, number][] = [
    [0, 0, 1938.05, 661.4], [-52.5, 34, 235.08, 1124.91], [52.5, -34, 2722.05, 596.96],
    [-41.5, 0, 959.76, 800.15], [20, 10, 2647.93, 731.65],
  ];
  for (const [x, y, u, v] of expected) {
    const [pu, pv] = project(x, y);
    assert.ok(Math.abs(pu - u) < 0.01 && Math.abs(pv - v) < 0.01, `(${x}, ${y}) -> (${pu}, ${pv}), want (${u}, ${v})`);
  }
  const [, head] = project(0, 0, 1.8);
  const [, feet] = project(0, 0);
  assert.ok(head < feet, "a point above the ground is drawn higher up");
});
