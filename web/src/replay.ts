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

// win.json entry. Same keys as every prediction, plus the three outcomes (docs/ARCHITECTURE.md, contract 2).
export interface WinEntry {
  event_id: number;
  half: number;
  time_ms: number;
  p_a_win: number;
  p_draw: number;
  p_b_win: number;
}

export interface NextEntry {
  event_id: number;
  half: number;
  time_ms: number;
  in_sample: boolean;
  probs: Record<string, number>;
}

export interface EventEntry extends Goal { event_id: number; class: string }

export function eventsFromCsv(text: string): EventEntry[] {
  const [head, ...lines] = text.trim().split(/\r?\n/);
  const columns = ["event_id", "half", "time_ms", "class", "team"].map((name) => head.split(",").indexOf(name));
  if (Math.min(...columns) < 0) throw new Error("not an events.csv");
  return lines.filter(Boolean).map((line) => {
    const fields = line.split(",");
    const [id, half, time, cls, team] = columns;
    return { event_id: Number(fields[id]), half: Number(fields[half]), time_ms: Number(fields[time]), class: fields[cls], team: fields[team] as Team };
  });
}

export function topNext(probs: Record<string, number>, acting: Team) {
  return Object.entries(probs).sort((a, b) => b[1] - a[1]).slice(0, 3).map(([key, probability]) => {
    const [eventClass, relation] = key.split("|");
    return { eventClass, team: relation === "same" ? acting : acting === "A" ? "B" : "A", probability };
  });
}

export function nextAt(predictions: NextEntry[], events: EventEntry[], tMs: number) {
  const entry = predictions[latestIndex(predictions, tMs)];
  const event = events[latestIndex(events, tMs)];
  if (!entry || !event || entry.event_id !== event.event_id || entry.half !== event.half || entry.time_ms !== event.time_ms) return null;
  return { entry, team: event.team, outcomes: topNext(entry.probs, event.team) };
}

// One half's entries, in file order (sorted by time). Each half's clock restarts near 0.
export function forHalf<T extends { half: number }>(entries: T[], half: number): T[] {
  return entries.filter((e) => e.half === half);
}

// Index of the last entry with time_ms <= tMs, or -1 before the half's first event. Ties go to the later row.
export function latestIndex(entries: { time_ms: number }[], tMs: number): number {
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

// There is no whistle in the event table. Keep the last forecast until
// the second video ends, and ignore endings before the last annotation.
export function finalResult(half: number, ended: boolean, tMs: number, lastEventMs: number | undefined, score: Record<Team, number>) {
  if (half !== 2 || !ended || lastEventMs === undefined || tMs < lastEventMs) return null;
  if (score.A === score.B) return "Draw";
  return score.A > score.B ? "A wins" : "B wins";
}

export interface Goal {
  half: number;
  time_ms: number;
  team: Team;
}

// The Goal rows of events.csv (columns: docs/ARCHITECTURE.md, contract 1). No field holds a comma.
export function goalsFromCsv(text: string): Goal[] {
  const [head, ...lines] = text.trim().split(/\r?\n/);
  const col = (name: string) => head.split(",").indexOf(name);
  const [h, t, c, tm] = ["half", "time_ms", "class", "team"].map(col);
  if (Math.min(h, t, c, tm) < 0) throw new Error("not an events.csv");
  return lines
    .map((l) => l.split(","))
    .filter((f) => f[c] === "Goal")
    .map((f) => ({ half: Number(f[h]), time_ms: Number(f[t]), team: f[tm] as Team }));
}

// Score after every goal up to this time of this half. Goals of the 1st half count in the 2nd.
export function scoreAt(goals: Goal[], half: number, tMs: number): Record<Team, number> {
  const out = { A: 0, B: 0 };
  for (const g of goals) if (g.half < half || (g.half === half && g.time_ms <= tMs)) out[g.team]++;
  return out;
}
