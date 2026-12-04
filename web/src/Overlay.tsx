import { type RefObject, useEffect, useRef } from "react";

import { clock, eventMs, type Goal, latestIndex, latestPerTeam, pct, scoreAt, type ShotEntry, type Team, type WinEntry } from "./replay.ts";
import { frameAt, projector, type Player, type Spot, spotsAt, type Tracks } from "./tracks.ts";
import { nextAt, type NextEntry, type EventEntry } from "./replay.ts";

// Kit colours on the video: team A wears blue, team B white. Goalkeepers in yellow.
const COLOR: Record<Team | "keeper", string> = { A: "#38bdf8", B: "#f1f5f9", keeper: "#facc15" };
// The shot model's baseline: the 1st-half positive rate, from python -m models.shot.report.
const BASE_RATE = 0.0933;
const RING_M = 0.7; // ground ring radius around each player
const HEAD_M = 1.9; // tags sit just above this height

const color = (p: Player) => (p.role === "goalkeeper" ? COLOR.keeper : COLOR[p.team]);

interface Scene {
  tracks: Tracks | null;
  rows: ShotEntry[];
  half: number;
  training: boolean;
  winRows: WinEntry[];
  goals: Goal[];
  nextRows: NextEntry[];
  eventRows: EventEntry[];
}

interface Box { x: number; y: number; w: number; h: number }
const overlaps = (a: Box, b: Box) => a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;

function players(ctx: CanvasRenderingContext2D, spots: Spot[], project: ReturnType<typeof projector>, s: number) {
  const px = (css: number) => css / s; // drawing happens in video pixels
  const lw = px(Math.max(1.2, 3 * s));
  // Points near a player, seen through the camera and anchored on the stored foot (positions are rounded to 0.1 m).
  const near = (sp: Spot, dx: number, dy: number, z = 0): [number, number] => {
    const [cu, cv] = project(sp.x, sp.y);
    const [u, v] = project(sp.x + dx, sp.y + dy, z);
    return [u - cu + sp.footX, v - cv + sp.footY];
  };
  // Rings: a circle on the ground, so near players get bigger rings.
  for (const sp of spots) {
    ctx.beginPath();
    for (let i = 0; i <= 24; i++) {
      const a = (i / 24) * 2 * Math.PI;
      const [u, v] = near(sp, RING_M * Math.cos(a), RING_M * Math.sin(a));
      if (i === 0) ctx.moveTo(u, v);
      else ctx.lineTo(u, v);
    }
    ctx.fillStyle = color(sp.player) + "33";
    ctx.fill();
    ctx.lineWidth = lw;
    ctx.strokeStyle = color(sp.player);
    ctx.stroke();
  }
  // Tags, nearest player first so near tags keep their place. Stacked tags move up with a leader line.
  const font = px(Math.min(20, Math.max(8, 22 * s))); // readable when small, not oversized on big or zoomed views
  ctx.font = `700 ${font}px system-ui, sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  const placed: Box[] = [];
  for (const sp of [...spots].sort((a, b) => b.footY - a.footY)) {
    const head = near(sp, 0, 0, HEAD_M);
    const text = `#${sp.player.jersey}`;
    const w = ctx.measureText(text).width + font * 0.7;
    const h = font * 1.35;
    const box = { x: head[0] - w / 2, y: head[1] - h - px(3), w, h };
    for (let tries = 0; tries < 6 && placed.some((b) => overlaps(b, box)); tries++) box.y -= h + px(2);
    if (box.y + h + px(3) < head[1] - 1) {
      ctx.beginPath();
      ctx.moveTo(head[0], box.y + h);
      ctx.lineTo(head[0], head[1]);
      ctx.lineWidth = px(1);
      ctx.strokeStyle = "#ffffffaa";
      ctx.stroke();
    }
    placed.push(box);
    ctx.fillStyle = color(sp.player);
    ctx.beginPath();
    ctx.roundRect(box.x, box.y, w, h, h / 2);
    ctx.fill();
    ctx.fillStyle = "#0b1220";
    ctx.fillText(text, head[0], box.y + h / 2 + font * 0.04);
  }
}

function minimap(ctx: CanvasRenderingContext2D, spots: Spot[], r: Box) {
  const w = r.w * 0.22;
  const pad = w * 0.04;
  const iw = w - 2 * pad;
  const ih = (iw * 68) / 105;
  const h = ih + 2 * pad;
  const x0 = r.x + (r.w - w) / 2;
  const y0 = r.y + r.h - h - Math.max(r.h * 0.03, 58); // clear of the native video controls
  const mx = (x: number) => x0 + pad + ((x + 52.5) / 105) * iw;
  const my = (y: number) => y0 + pad + ((y + 34) / 68) * ih; // far touchline on top, as in the video
  ctx.fillStyle = "rgba(6, 18, 12, 0.78)";
  ctx.beginPath();
  ctx.roundRect(x0, y0, w, h, pad);
  ctx.fill();
  ctx.strokeStyle = "rgba(255, 255, 255, 0.55)";
  ctx.lineWidth = Math.max(1, w / 400);
  ctx.strokeRect(mx(-52.5), my(-34), iw, ih);
  ctx.beginPath();
  ctx.moveTo(mx(0), my(-34));
  ctx.lineTo(mx(0), my(34));
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(mx(0), my(0), (9.15 / 105) * iw, 0, 2 * Math.PI);
  ctx.stroke();
  for (const sx of [-1, 1]) {
    for (const [d, hy] of [[16.5, 20.16], [5.5, 9.16]]) {
      const a = mx(sx * 52.5);
      const b = mx(sx * (52.5 - d));
      ctx.strokeRect(Math.min(a, b), my(-hy), Math.abs(b - a), my(hy) - my(-hy));
    }
  }
  const dot = Math.max(3, w / 70);
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.font = `700 ${dot * 1.05}px system-ui, sans-serif`;
  for (const sp of spots) {
    ctx.beginPath();
    ctx.arc(mx(sp.x), my(sp.y), dot, 0, 2 * Math.PI);
    ctx.fillStyle = color(sp.player);
    ctx.fill();
    ctx.lineWidth = Math.max(1, dot / 5);
    ctx.strokeStyle = "#0b1220";
    ctx.stroke();
    if (dot >= 7) {
      ctx.fillStyle = "#0b1220";
      ctx.fillText(sp.player.jersey, mx(sp.x), my(sp.y) + dot * 0.05);
    }
  }
}

function hud(ctx: CanvasRenderingContext2D, scene: Scene, tMs: number, r: Box) {
  if (scene.rows.length === 0) return;
  const w = Math.max(210, r.w * 0.2);
  const u = w / 100; // layout unit
  const x0 = r.x + r.h * 0.03;
  const y0 = r.y + r.h * 0.04;
  const h = 40 * u;
  const i = latestIndex(scene.rows, tMs);
  const acting = i >= 0 ? scene.rows[i].team : null;
  const teams = latestPerTeam(scene.rows, tMs);
  ctx.fillStyle = "rgba(6, 12, 20, 0.8)";
  ctx.beginPath();
  ctx.roundRect(x0, y0, w, h, 3 * u);
  ctx.fill();
  ctx.textBaseline = "alphabetic";
  ctx.textAlign = "left";
  ctx.fillStyle = "#ffffff";
  ctx.font = `800 ${6.2 * u}px system-ui, sans-serif`;
  ctx.fillText("SHOT CHANCE", x0 + 5 * u, y0 + 9.5 * u);
  ctx.textAlign = "right";
  ctx.font = `600 ${5 * u}px system-ui, sans-serif`;
  ctx.fillStyle = "#cbd5e1";
  ctx.fillText(`${scene.half === 1 ? "1st" : "2nd"} half ${clock(tMs)}`, x0 + w - 5 * u, y0 + 9.5 * u);
  ctx.textAlign = "left";
  ctx.font = `500 ${4.2 * u}px system-ui, sans-serif`;
  ctx.fillText("next 10 events, from each team's latest event", x0 + 5 * u, y0 + 15 * u);
  const bx = x0 + 13 * u;
  const bw = w - 36 * u;
  (["A", "B"] as const).forEach((t, k) => {
    const y = y0 + 19 * u + k * 7.5 * u;
    const p = teams[t]?.p_shot;
    ctx.globalAlpha = acting === t ? 1 : 0.6;
    ctx.fillStyle = COLOR[t];
    ctx.font = `800 ${5.4 * u}px system-ui, sans-serif`;
    ctx.fillText(t, x0 + 5 * u, y + 4.4 * u);
    ctx.fillStyle = "rgba(255, 255, 255, 0.15)";
    ctx.fillRect(bx, y, bw, 5 * u);
    if (p !== undefined) {
      ctx.fillStyle = COLOR[t];
      ctx.fillRect(bx, y, bw * p, 5 * u);
    }
    ctx.fillStyle = "#ffffff";
    ctx.textAlign = "right";
    ctx.fillText(p === undefined ? "–" : pct(p), x0 + w - 5 * u, y + 4.4 * u);
    ctx.textAlign = "left";
    ctx.globalAlpha = 1;
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(bx + bw * BASE_RATE, y - 0.8 * u, Math.max(1, 0.5 * u), 6.6 * u); // base-rate tick
  });
  ctx.font = `500 ${4 * u}px system-ui, sans-serif`;
  ctx.fillStyle = "#cbd5e1";
  ctx.fillText(`white tick: base rate ${pct(BASE_RATE)}`, x0 + 5 * u, y0 + 37 * u);
  ctx.fillStyle = scene.training ? "#facc15" : "#86efac";
  ctx.textAlign = "right";
  ctx.fillText(scene.training ? "training data" : "held-out half", x0 + w - 5 * u, y0 + 37 * u);
  ctx.textAlign = "left";
}

// Win chance box under the shot box (or at the top when there is no shot.json): score, and one bar split into A win, draw, B win.
function winHud(ctx: CanvasRenderingContext2D, scene: Scene, tMs: number, r: Box) {
  const i = latestIndex(scene.winRows, tMs);
  if (scene.winRows.length === 0) return;
  const w = Math.max(210, r.w * 0.2);
  const u = w / 100;
  const x0 = r.x + r.h * 0.03;
  const y0 = r.y + r.h * 0.04 + (scene.rows.length > 0 ? 42 * u : 0);
  const h = 31 * u;
  const e = i >= 0 ? scene.winRows[i] : null;
  const score = scoreAt(scene.goals, scene.half, tMs);
  ctx.fillStyle = "rgba(6, 12, 20, 0.8)";
  ctx.beginPath();
  ctx.roundRect(x0, y0, w, h, 3 * u);
  ctx.fill();
  ctx.textBaseline = "alphabetic";
  ctx.textAlign = "left";
  ctx.fillStyle = "#ffffff";
  ctx.font = `800 ${6.2 * u}px system-ui, sans-serif`;
  ctx.fillText("WIN CHANCE", x0 + 5 * u, y0 + 9.5 * u);
  ctx.textAlign = "right";
  ctx.fillText(`A ${score.A} – ${score.B} B`, x0 + w - 5 * u, y0 + 9.5 * u);
  ctx.textAlign = "left";
  ctx.font = `500 ${4.2 * u}px system-ui, sans-serif`;
  ctx.fillStyle = "#cbd5e1";
  ctx.fillText("after the latest event, assumed goal rates", x0 + 5 * u, y0 + 15 * u);
  const bx = x0 + 5 * u;
  const bw = w - 10 * u;
  const by = y0 + 18.5 * u;
  const parts: [number, string][] = e
    ? [[e.p_a_win, COLOR.A], [e.p_draw, "#64748b"], [e.p_b_win, COLOR.B]]
    : [];
  let x = bx;
  for (const [p, c] of parts) {
    ctx.fillStyle = c;
    ctx.fillRect(x, by, bw * p, 5 * u);
    x += bw * p;
  }
  if (!e) {
    ctx.fillStyle = "rgba(255, 255, 255, 0.15)";
    ctx.fillRect(bx, by, bw, 5 * u);
  }
  ctx.font = `700 ${4.6 * u}px system-ui, sans-serif`;
  ctx.fillStyle = COLOR.A;
  ctx.fillText(e ? `A ${pct(e.p_a_win)}` : "A –", bx, y0 + 29 * u);
  ctx.fillStyle = "#cbd5e1";
  ctx.textAlign = "center";
  ctx.fillText(e ? `draw ${pct(e.p_draw)}` : "draw –", bx + bw / 2, y0 + 29 * u);
  ctx.fillStyle = COLOR.B;
  ctx.textAlign = "right";
  ctx.fillText(e ? `B ${pct(e.p_b_win)}` : "B –", bx + bw, y0 + 29 * u);
  ctx.textAlign = "left";
}

function nextHud(ctx: CanvasRenderingContext2D, scene: Scene, tMs: number, r: Box) {
  if (r.w < 640 || scene.nextRows.length === 0) return; // narrow screens have the accessible text panel below
  const current = nextAt(scene.nextRows, scene.eventRows, tMs);
  const w = Math.max(260, r.w * 0.25), u = w / 100;
  const x = r.x + r.w - w - r.h * 0.03, y = r.y + r.h * 0.04;
  ctx.fillStyle = "rgba(6, 12, 20, 0.8)";
  ctx.beginPath(); ctx.roundRect(x, y, w, 47 * u, 3 * u); ctx.fill();
  ctx.textAlign = "left"; ctx.textBaseline = "alphabetic"; ctx.fillStyle = "#ffffff";
  ctx.font = `800 ${6.2 * u}px system-ui, sans-serif`;
  ctx.fillText("NEXT MOVE", x + 5 * u, y + 9.5 * u);
  if (!current) { ctx.font = `500 ${4.5 * u}px system-ui, sans-serif`; ctx.fillText("No matching event yet", x + 5 * u, y + 20 * u); return; }
  current.outcomes.forEach((outcome, index) => {
    ctx.font = `600 ${4.6 * u}px system-ui, sans-serif`;
    ctx.fillStyle = COLOR[outcome.team as Team]; ctx.textAlign = "left";
    ctx.fillText(`${outcome.team}: ${outcome.eventClass}`, x + 5 * u, y + (20 + index * 8) * u, w - 25 * u);
    ctx.textAlign = "right"; ctx.fillText(pct(outcome.probability), x + w - 5 * u, y + (20 + index * 8) * u);
  });
  ctx.textAlign = "left"; ctx.fillStyle = "#cbd5e1"; ctx.font = `500 ${4 * u}px system-ui, sans-serif`;
  ctx.fillText(current.entry.in_sample ? "training data" : "out of sample", x + 5 * u, y + 44 * u);
}

function paint(ctx: CanvasRenderingContext2D, w: number, h: number, vw: number, vh: number, scene: Scene, videoS: number) {
  ctx.clearRect(0, 0, w, h);
  if (!vw || !vh) return;
  const s = Math.min(w / vw, h / vh); // the video is letterboxed inside its element
  const r = { x: (w - vw * s) / 2, y: (h - vh * s) / 2, w: vw * s, h: vh * s };
  const tMs = eventMs(videoS, scene.half);
  const t = scene.tracks;
  if (t) {
    const spots = spotsAt(t, frameAt(t.meta, tMs));
    ctx.save();
    ctx.translate(r.x, r.y);
    ctx.scale(s, s);
    players(ctx, spots, projector(t.meta.camera), s);
    ctx.restore();
    minimap(ctx, spots, r);
  }
  hud(ctx, scene, tMs, r);
  winHud(ctx, scene, tMs, r);
  nextHud(ctx, scene, tMs, r);
}

// Draws over the video on every frame it presents, so tags follow players during playback and seeking.
export default function Overlay({ video, scene }: { video: RefObject<HTMLVideoElement | null>; scene: Scene }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const v = video.current;
    const c = canvas.current;
    if (!v || !c) return;
    let last = v.currentTime;
    const draw = (videoS = last) => {
      last = videoS;
      const dpr = window.devicePixelRatio || 1;
      const w = c.clientWidth;
      const h = c.clientHeight;
      if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) {
        c.width = Math.round(w * dpr);
        c.height = Math.round(h * dpr);
      }
      const ctx = c.getContext("2d");
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      paint(ctx, w, h, v.videoWidth, v.videoHeight, scene, videoS);
    };
    let alive = true;
    let id = 0;
    const onFrame = (_now: number, m: VideoFrameCallbackMetadata) => {
      draw(m.mediaTime);
      if (alive) id = v.requestVideoFrameCallback(onFrame);
    };
    id = v.requestVideoFrameCallback(onFrame);
    const onSeeked = () => draw(v.currentTime);
    v.addEventListener("seeked", onSeeked);
    v.addEventListener("loadeddata", onSeeked);
    const ro = new ResizeObserver(() => draw());
    ro.observe(c);
    draw(v.currentTime);
    return () => {
      alive = false;
      v.cancelVideoFrameCallback(id);
      v.removeEventListener("seeked", onSeeked);
      v.removeEventListener("loadeddata", onSeeked);
      ro.disconnect();
    };
  }, [video, scene]);
  return <canvas ref={canvas} className="overlay" />;
}
