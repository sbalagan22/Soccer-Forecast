import assert from "node:assert/strict";
import { test } from "node:test";

import { clock, eventMs, forHalf, goalsFromCsv, latestIndex, latestPerTeam, scoreAt, type ShotEntry, type Team } from "./replay.ts";
import { eventsFromCsv, finalResult, nextAt, topNext, type NextEntry } from "./replay.ts";

test("only the completed second video can confirm the result", () => {
  const score = { A: 3, B: 1 };
  assert.equal(finalResult(1, true, 2000, 1800, score), null);
  assert.equal(finalResult(2, true, 2000, undefined, score), null);
  assert.equal(finalResult(2, true, 1799, 1800, score), null);
  assert.equal(finalResult(2, true, 2000, 1800, score), "A wins");
  assert.equal(finalResult(2, false, 1900, 1800, score), null);
  assert.equal(finalResult(2, true, 1800, 1800, { A: 1, B: 2 }), "B wins");
  assert.equal(finalResult(2, true, 1800, 1800, { A: 1, B: 1 }), "Draw");
});

function entry(event_id: number, half: number, time_ms: number, team: Team): ShotEntry {
  return { event_id, half, time_ms, team, in_sample: half === 1, p_shot: event_id / 100, p_goal_estimate: 0 };
}

const ENTRIES = [
  entry(1, 1, 1000, "B"),
  entry(2, 1, 3000, "A"),
  entry(3, 1, 3000, "A"), // same millisecond as event 2
  entry(4, 1, 9000, "A"),
  entry(5, 2, 500, "B"), // the 2nd half's clock restarts near 0
  entry(6, 2, 4000, "A"),
];

test("forHalf keeps one half, in file order", () => {
  assert.deepEqual(forHalf(ENTRIES, 1).map((e) => e.event_id), [1, 2, 3, 4]);
  assert.deepEqual(forHalf(ENTRIES, 2).map((e) => e.event_id), [5, 6]);
});

test("latestIndex picks the last entry at or before the time", () => {
  const h1 = forHalf(ENTRIES, 1);
  assert.equal(latestIndex(h1, 999), -1); // before the first event
  assert.equal(latestIndex(h1, 1000), 0); // exactly at an event
  assert.equal(latestIndex(h1, 2999), 0);
  assert.equal(latestIndex(h1, 3000), 2); // tie: the later row wins
  assert.equal(latestIndex(h1, 1e9), 3); // after the last event
  assert.equal(latestIndex([], 5000), -1);
});

test("a 2nd-half time never shows a 1st-half prediction", () => {
  const h2 = forHalf(ENTRIES, 2);
  assert.equal(latestIndex(h2, 400), -1); // the 1st half had an event by 0:01, the 2nd half has none yet
  assert.equal(h2[latestIndex(h2, 4000)].event_id, 6);
});

test("latestPerTeam gives each team its own latest event", () => {
  const h1 = forHalf(ENTRIES, 1);
  assert.deepEqual(latestPerTeam(h1, 500), { A: null, B: null });
  const at2000 = latestPerTeam(h1, 2000);
  assert.equal(at2000.A, null);
  assert.equal(at2000.B?.event_id, 1);
  const at9000 = latestPerTeam(h1, 9000);
  assert.equal(at9000.A?.event_id, 4);
  assert.equal(at9000.B?.event_id, 1);
});

test("clock shows minutes and seconds into the half", () => {
  assert.equal(clock(0), "0:00");
  assert.equal(clock(61_999), "1:01");
  assert.equal(clock(2_699_400), "44:59");
});

test("eventMs removes each half's video start", () => {
  assert.equal(eventMs(12.345, 1), 12345);
  assert.equal(eventMs(1.0, 2), 0); // the 2nd half's first frame
  assert.equal(eventMs(2316.76, 2), 2315760);
  assert.equal(eventMs(0.4, 2), 0); // before the first frame
});

const CSV = [
  "event_id,half,time_ms,frame,class,team,actor_id,x_m,y_m",
  "1,1,1000,25,Pass,A,1,0,0",
  "2,1,3000,75,Goal,A,2,40,0",
  "3,2,500,12,Goal,B,3,40,0",
  "4,2,900,22,Shot,A,4,,",
].join("\n");

test("goalsFromCsv keeps only Goal rows", () => {
  assert.deepEqual(goalsFromCsv(CSV), [
    { half: 1, time_ms: 3000, team: "A" },
    { half: 2, time_ms: 500, team: "B" },
  ]);
  assert.throws(() => goalsFromCsv("a,b\n1,2"));
});

test("scoreAt counts goals so far, and carries the 1st half into the 2nd", () => {
  const goals = goalsFromCsv(CSV);
  assert.deepEqual(scoreAt(goals, 1, 2999), { A: 0, B: 0 });
  assert.deepEqual(scoreAt(goals, 1, 3000), { A: 1, B: 0 });
  assert.deepEqual(scoreAt(goals, 2, 0), { A: 1, B: 0 }); // the 2nd half starts with the 1st half's goals
  assert.deepEqual(scoreAt(goals, 2, 500), { A: 1, B: 1 });
});

test("next moves label same/other relative to the current event's actual team", () => {
  const p = { "Pass|same": 0.6, "Drive|other": 0.3, "High Pass|same": 0.1 };
  assert.deepEqual(topNext(p, "B"), [
    { eventClass: "Pass", team: "B", probability: 0.6 },
    { eventClass: "Drive", team: "A", probability: 0.3 },
    { eventClass: "High Pass", team: "B", probability: 0.1 },
  ]);
  assert.equal(topNext(p, "A")[0].team, "A");
});

test("next moves use the same second-half clock and never show a future or mismatched event", () => {
  const events = eventsFromCsv(CSV);
  const predictions: NextEntry[] = [
    { event_id: 3, half: 2, time_ms: 500, in_sample: false, probs: { "Pass|same": 1 } },
    { event_id: 4, half: 2, time_ms: 900, in_sample: false, probs: { "Drive|other": 1 } },
  ];
  const h2 = forHalf(events, 2);
  assert.equal(nextAt(predictions, h2, eventMs(1.499, 2)), null);
  assert.equal(nextAt(predictions, h2, eventMs(1.5, 2))?.team, "B");
  assert.equal(nextAt(predictions, h2, eventMs(1.9, 2))?.entry.event_id, 4);
  assert.equal(nextAt(predictions.slice(0, 1), h2, 900), null);
  assert.equal(nextAt(predictions, forHalf(events, 1), 500), null);
});

test("CSV events preserve the acting team and empty positions, and reject missing event columns", () => {
  const rows = eventsFromCsv(CSV);
  assert.equal(rows.length, 4);
  assert.deepEqual(rows[3], { event_id: 4, half: 2, time_ms: 900, class: "Shot", team: "A" });
  assert.throws(() => eventsFromCsv("half,time_ms,class,team\n1,0,Pass,A"));
});
