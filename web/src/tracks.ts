// Player positions for the overlay, from web/tracks.py. Display only: annotated tracking, not detection.
import type { Team } from "./replay.ts";

export interface Player {
  track_id: number;
  player_id: number;
  jersey: string;
  role: string; // "player" or "goalkeeper"
  team: Team;
}

export interface TrackMeta {
  schema_version: number;
  half: number;
  fps: number;
  frames: number;
  width: number;
  height: number;
  missing: number;
  camera: number[];
  players: Player[];
}

export interface Tracks {
  meta: TrackMeta;
  data: Int16Array; // [frame][player][foot_x, foot_y, pitch_x_dm, pitch_y_dm]
}

export interface Spot {
  player: Player;
  footX: number; // video pixels
  footY: number;
  x: number; // pitch metres, not flipped: matches the camera view
  y: number;
}

export async function loadTracks(half: number): Promise<Tracks> {
  const [m, b] = await Promise.all([fetch(`/tracks${half}.json`), fetch(`/tracks${half}.bin`)]);
  // The dev server answers a missing file with its HTML page, not a 404.
  if (!m.ok || !b.ok || !m.headers.get("content-type")?.includes("json")) throw new Error("file not found");
  const meta: TrackMeta = await m.json();
  const data = new Int16Array(await b.arrayBuffer()); // little-endian, like every browser's platform
  if (meta.schema_version !== 1 || data.length !== meta.frames * meta.players.length * 4) {
    throw new Error("track file does not match its .json");
  }
  return { meta, data };
}

// Video frame at an event-clock time, or -1 outside the half.
export function frameAt(meta: TrackMeta, tMs: number): number {
  const f = Math.round((tMs * meta.fps) / 1000);
  return f >= 0 && f < meta.frames ? f : -1;
}

export function spotsAt({ meta, data }: Tracks, frame: number): Spot[] {
  if (frame < 0) return [];
  const n = meta.players.length;
  const out: Spot[] = [];
  for (let p = 0; p < n; p++) {
    const i = (frame * n + p) * 4;
    if (data[i] === meta.missing) continue;
    out.push({ player: meta.players[p], footX: data[i], footY: data[i + 1], x: data[i + 2] / 10, y: data[i + 3] / 10 });
  }
  return out;
}

// Same camera as web/camera.py project(), plus a height z (metres) for points above the ground.
export function projector(cam: number[]): (x: number, y: number, z?: number) => [number, number] {
  const [cx, cy, cz, w1, w2, w3, f, cu, cv] = cam;
  const th = Math.hypot(w1, w2, w3);
  const [kx, ky, kz] = th > 1e-12 ? [w1 / th, w2 / th, w3 / th] : [0, 0, 0];
  const s = Math.sin(th);
  const c = 1 - Math.cos(th);
  // Rodrigues: R = I + sin(th) K + (1 - cos(th)) K^2, applied to the base axes.
  const rot = (v: number[]): number[] => {
    const kv = [ky * v[2] - kz * v[1], kz * v[0] - kx * v[2], kx * v[1] - ky * v[0]];
    const kkv = [ky * kv[2] - kz * kv[1], kz * kv[0] - kx * kv[2], kx * kv[1] - ky * kv[0]];
    return v.map((x, i) => x + s * kv[i] + c * kkv[i]);
  };
  const right = rot([1, 0, 0]);
  const down = rot([0, 0, -1]);
  const fwd = rot([0, -1, 0]);
  const dot = (a: number[], b: number[]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  return (x, y, z = 0) => {
    const d = [x - cx, y - cy, z - cz];
    const xc = dot(d, right);
    const yc = dot(d, down);
    const zc = dot(d, fwd);
    return [cu + f * Math.atan2(xc, zc), cv + f * Math.atan2(yc, Math.hypot(xc, zc))];
  };
}
