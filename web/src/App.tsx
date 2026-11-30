import { useEffect, useMemo, useRef, useState } from "react";

import { clock, forHalf, latestIndex, latestPerTeam, pct, type ShotEntry, type Team } from "./replay.ts";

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

export default function App() {
  const [entries, setEntries] = useState<ShotEntry[]>([]);
  const [loadError, setLoadError] = useState("");
  const [half, setHalf] = useState<Half>(1);
  const [tMs, setTMs] = useState(0);
  const [videoError, setVideoError] = useState(false);
  const video = useRef<HTMLVideoElement>(null);

  useEffect(() => {
    loadShot().then(setEntries, (e: Error) => setLoadError(e.message));
  }, []);

  const rows = useMemo(() => forHalf(entries, half), [entries, half]);
  const i = latestIndex(rows, tMs);
  const latest = i >= 0 ? rows[i] : null;
  const teams = latestPerTeam(rows, tMs);
  const training = rows.some((e) => e.in_sample);
  const sync = () => setTMs(Math.round((video.current?.currentTime ?? 0) * 1000));

  function pick(h: Half) {
    setHalf(h);
    setTMs(0);
    setVideoError(false);
  }

  return (
    <main>
      <h1>Shot chance replay, match 117092</h1>
      <nav>
        {([1, 2] as const).map((h) => (
          <button key={h} aria-pressed={half === h} onClick={() => pick(h)}>
            {h === 1 ? "1st" : "2nd"} half
          </button>
        ))}
      </nav>
      <video key={half} ref={video} src={`/half${half}.mp4`} controls preload="metadata"
        onTimeUpdate={sync} onSeeked={sync} onError={() => setVideoError(true)} />
      {videoError && <p className="warn">Cannot play web/public/half{half}.mp4. See web/README.md.</p>}
      {loadError && <p className="warn">Cannot load web/public/shot.json: {loadError}. See web/README.md.</p>}

      <section>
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

      <footer>Video and event data: SoccerTrack v2, CC BY 4.0. Shot chance: models/shot.</footer>
    </main>
  );
}
