// Lookups for the replay page. shot.json format: docs/ARCHITECTURE.md, contract 2.
export type Team = "A" | "B";

export interface ShotEntry {
  event_id: number;
  half: number;
  time_ms: number; // from the start of that half's video
  in_sample: boolean;
  team: Team;
  p_shot: number;
  p_goal_estimate: number;
}

// One half's entries, in file order (sorted by time). Each half's clock restarts near 0.
export function forHalf(entries: ShotEntry[], half: number): ShotEntry[] {
  return entries.filter((e) => e.half === half);
}

// Index of the last entry with time_ms <= tMs, or -1 before the half's first event. Ties go to the later row.
export function latestIndex(entries: ShotEntry[], tMs: number): number {
  let lo = 0;
  let hi = entries.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (entries[mid].time_ms <= tMs) lo = mid + 1;
    else hi = mid;
  }
  return lo - 1;
}

// Each team's value from its own latest event at or before tMs (guide: docs/MODEL_3_SCORING.md, Replay).
export function latestPerTeam(entries: ShotEntry[], tMs: number): Record<Team, ShotEntry | null> {
  const out: Record<Team, ShotEntry | null> = { A: null, B: null };
  for (let i = latestIndex(entries, tMs); i >= 0 && !(out.A && out.B); i--) {
    out[entries[i].team] ??= entries[i];
  }
  return out;
}

// Video time of each half's first frame. Events and tracks count from that frame. The 2nd-half file's
// video stream starts at 1.000 s (ffprobe start_time); Chrome shows its first frame from currentTime 1.0.
export const VIDEO_START_S: Record<number, number> = { 1: 0, 2: 1.0 };

// Event-clock milliseconds shown at a video time.
export function eventMs(videoS: number, half: number): number {
  return Math.max(0, Math.round((videoS - VIDEO_START_S[half]) * 1000));
}

export function clock(ms: number): string {
  const s = Math.floor(ms / 1000);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

export function pct(p: number): string {
  return `${(p * 100).toFixed(1)}%`;
}
