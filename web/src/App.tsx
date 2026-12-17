import { useEffect, useMemo, useRef, useState } from "react";

import Overlay from "./Overlay.tsx";
import { clock, eventMs, forHalf, type Goal, latestIndex, latestPerTeam, pct, scoreAt, type ShotEntry, type Team, type WinEntry } from "./replay.ts";
import { loadTracks, type Tracks } from "./tracks.ts";
import { eventsFromCsv, finalResult, nextAt, type NextEntry, type EventEntry } from "./replay.ts";

type Half = 1 | 2;
// From data_prep: team A is the left side in the 1st half, and sides swap at half time.
const SIDE: Record<Half, Record<Team, string>> = { 1: { A: "left", B: "right" }, 2: { A: "right", B: "left" } };

async function loadShot(): Promise<ShotEntry[]> {
  const r = await fetch("/shot.json");
  // The dev server answers a missing file with its HTML page, not a 404.
  if (!r.ok || !r.headers.get("content-type")?.includes("json")) throw new Error("file not found");
  const d = await r.json();
  if (d.schema_version !== 1 || d.model !== "shot" || !Array.isArray(d.predictions)) {
    throw new Error("not a shot.json with schema_version 1");
  }
  return d.predictions;
}

async function loadWin(): Promise<WinEntry[]> {
  const r = await fetch("/win.json");
  if (!r.ok || !r.headers.get("content-type")?.includes("json")) throw new Error("file not found");
  const d = await r.json();
  if (d.schema_version !== 1 || d.model !== "win" || !Array.isArray(d.predictions)) {
    throw new Error("not a win.json with schema_version 1");
  }
  return d.predictions;
}

async function loadEvents(): Promise<EventEntry[]> {
  const r = await fetch("/events.csv");
  if (!r.ok || r.headers.get("content-type")?.includes("html")) throw new Error("file not found");
  return eventsFromCsv(await r.text());
}

async function loadNext(): Promise<NextEntry[]> {
  const response = await fetch("/next.json");
  if (!response.ok || !response.headers.get("content-type")?.includes("json")) throw new Error("file not found");
  const payload = await response.json();
  if (payload.schema_version !== 1 || payload.model !== "next" || !Array.isArray(payload.predictions)) throw new Error("not a next.json with schema_version 1");
  for (const entry of payload.predictions) {
    const values = Object.values(entry.probs ?? {});
    if (typeof entry.in_sample !== "boolean" || values.length !== 24 || values.some((p) => typeof p !== "number" || !Number.isFinite(p) || p < 0 || p > 1)) throw new Error("invalid 24-outcome probabilities");
  }
  return payload.predictions;
}

export default function App() {
  const [entries, setEntries] = useState<ShotEntry[]>([]);
  const [loadError, setLoadError] = useState("");
  const [win, setWin] = useState<WinEntry[]>([]);
  const [goals, setGoals] = useState<Goal[]>([]);
  const [winError, setWinError] = useState("");
  const [next, setNext] = useState<NextEntry[]>([]);
  const [events, setEvents] = useState<EventEntry[]>([]);
  const [nextError, setNextError] = useState("");
  const [half, setHalf] = useState<Half>(1);
  const [tMs, setTMs] = useState(0);
  const [ended, setEnded] = useState(false);
  const [videoError, setVideoError] = useState(false);
  const [tracks, setTracks] = useState<Tracks | null>(null);
  const [tracksError, setTracksError] = useState("");
  const video = useRef<HTMLVideoElement>(null);
  const stage = useRef<HTMLDivElement>(null);

  useEffect(() => {
    loadShot().then(setEntries, (e: Error) => setLoadError(e.message));
  }, []);

  useEffect(() => {
    loadWin().then(setWin, (e: Error) => setWinError(e.message));
    loadEvents().then((rows) => {
      setEvents(rows);
      setGoals(rows.filter((row) => row.class === "Goal"));
    }, (e: Error) => setWinError(`events.csv: ${e.message}`));
    loadNext().then(setNext, (e: Error) => setNextError(e.message));
  }, []);

  useEffect(() => {
    let live = true;
    setTracks(null);
    setTracksError("");
    loadTracks(half).then(
      (t) => live && setTracks(t),
      (e: Error) => live && setTracksError(e.message),
    );
    return () => {
      live = false;
    };
  }, [half]);

  const rows = useMemo(() => forHalf(entries, half), [entries, half]);
  const i = latestIndex(rows, tMs);
  const latest = i >= 0 ? rows[i] : null;
  const teams = latestPerTeam(rows, tMs);
  const training = rows.some((e) => e.in_sample);
  const winRows = useMemo(() => forHalf(win, half), [win, half]);
  const wi = latestIndex(winRows, tMs);
  const winNow = wi >= 0 ? winRows[wi] : null;
  const score = scoreAt(goals, half, tMs);
  const nextRows = useMemo(() => forHalf(next, half), [next, half]);
  const eventRows = useMemo(() => forHalf(events, half), [events, half]);
  const nextNow = nextAt(nextRows, eventRows, tMs);
  const sync = () => {
    setTMs(eventMs(video.current?.currentTime ?? 0, half));
    setEnded(video.current?.ended ?? false);
  };
  const outcome = finalResult(half, ended, tMs, eventRows.at(-1)?.time_ms, score);
  const result = outcome && (
    <strong>Full time · A {score.A} – {score.B} B · {outcome} 100.0%</strong>
  );
  const scene = useMemo(() => ({ tracks, rows, half, training, winRows, goals, nextRows, eventRows }), [tracks, rows, half, training, winRows, goals, nextRows, eventRows]);

  function pick(h: Half) {
    if (h === half) return;
    setHalf(h);
    setEnded(false);
    setTMs(0);
    setVideoError(false);
  }

  return (
    <main>
      <h1>Soccer Forecast replay, match 117092</h1>
      <nav>
        {([1, 2] as const).map((h) => (
          <button key={h} aria-pressed={half === h} onClick={() => pick(h)}>
            {h === 1 ? "1st" : "2nd"} half
          </button>
        ))}
      </nav>
      <div className="stage" ref={stage}>
        {/* Native full screen would hide the overlay, so the button below enlarges the whole stage instead. */}
        <video key={half} ref={video} src={`/half${half}.mp4`} controls controlsList="nofullscreen" preload="metadata"
          onTimeUpdate={sync} onSeeked={sync} onEnded={sync} onPlay={sync} onError={() => setVideoError(true)} />
        {result ? (
          <div style={{ position: "absolute", top: "4%", left: "3%", background: "#060c14", color: "white", padding: "0.75em", pointerEvents: "none" }}>
            {result}
          </div>
        ) : <Overlay video={video} scene={scene} />}
      </div>
      <button onClick={() => stage.current?.requestFullscreen()}>Full screen</button>
      {videoError && <p className="warn">Cannot play web/public/half{half}.mp4. See web/README.md.</p>}
      {tracksError && <p className="warn">No player overlay: cannot load web/public/tracks{half}.bin/.json ({tracksError}). See web/README.md.</p>}
      {winError && <p className="warn">Cannot load web/public/win.json or events.csv: {winError}. See web/README.md.</p>}
      {loadError && <p className="warn">Cannot load web/public/shot.json: {loadError}. See web/README.md.</p>}
      {nextError && <p className="warn">Cannot load web/public/next.json: {nextError}. See web/README.md.</p>}

      {result ? <p role="status">{result}</p> : <>
      <section aria-label="Next move predictions" className="next-move">
        <h2>Next move</h2>
        {nextNow ? <>
          <p>After event {nextNow.entry.event_id} at {clock(nextNow.entry.time_ms)}; team {nextNow.team} just acted.</p>
          <ol>{nextNow.outcomes.map((outcome) => <li key={`${outcome.eventClass}-${outcome.team}`}>
            <span>Team {outcome.team}: {outcome.eventClass}</span> <strong>{pct(outcome.probability)}</strong>
          </li>)}</ol>
          <p className="small">{nextNow.entry.in_sample ? "Training-half predictions: fitted on these events." : "Out-of-sample predictions."} Top three of 24 outcomes; percentages need not sum to 100%.</p>
        </> : <p>{nextError ? "Next Move is unavailable; win and shot predictions remain available." : "No matching event yet in this half."}</p>}
      </section>

      <section>
        {winRows.length > 0 && (
          <>
            <p className="small">Win chance after the latest event ({winNow ? clock(winNow.time_ms) : "none yet"}). Assumed goal rates, not validated.</p>
            <p className="big">
              A {score.A} – {score.B} B
            </p>
            {winNow && (
              <p>
                A wins {pct(winNow.p_a_win)} · draw {pct(winNow.p_draw)} · B wins {pct(winNow.p_b_win)}
              </p>
            )}
          </>
        )}
        {rows.length > 0 && (
          <p className={training ? "badge training" : "badge"}>
            {training
              ? "Training data: the model was fitted on these 1st-half events, so its numbers here are not a fair test."
              : "Held-out half: the model never saw these events."}
          </p>
        )}
        <p>Video time {clock(tMs)} into the {half === 1 ? "1st" : "2nd"} half</p>
        {latest ? (
          <>
            <p className="big">{pct(latest.p_shot)}</p>
            <p>
              Chance team {latest.team} has a shot or goal within the next 10 events, from event{" "}
              {latest.event_id} at {clock(latest.time_ms)}.
            </p>
            <p className="small">
              Goal estimate {pct(latest.p_goal_estimate)}: a rough heuristic (shot chance × a fixed
              goals-per-shot rate), not validated.
            </p>
            <table>
              <thead>
                <tr><th>Team</th><th>Shot chance</th><th>From its latest event at</th></tr>
              </thead>
              <tbody>
                {(["A", "B"] as const).map((t) => (
                  <tr key={t} className={latest.team === t ? "acting" : ""}>
                    <td>{t} ({SIDE[half][t]} side)</td>
                    <td>{teams[t] ? pct(teams[t].p_shot) : "–"}</td>
                    <td>{teams[t] ? clock(teams[t].time_ms) : "no event yet"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </>
        ) : (
          rows.length > 0 && <p>No event yet in this half.</p>
        )}
      </section>

      </>}
      <footer>Video and event data: SoccerTrack v2, CC BY 4.0. Win: models/win. Next move: models/next. Shot: models/shot.</footer>
    </main>
  );
}
