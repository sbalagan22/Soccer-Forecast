# Soccer Forecast

Replay SoccerTrack v2 match 117092 with three forecasts updated after each of its 2,085 annotated events. The React page synchronizes both halves with the match clock, player tags and a minimap. It relies on existing event and tracking annotations. It cannot detect events in new footage.

| Forecast | What the number means |
| --- | --- |
| [Win Chance](docs/MODEL_1_WIN.md) | Team A win, draw and Team B win given the score and time left. A Poisson formula assumes equal scoring rates. One result cannot validate these probabilities. |
| [Next Move](models/next/README.md) | The three likeliest combinations of event class and team out of 24. The model uses the current class and pitch third. The three displayed percentages need not add to 100%. |
| [Shot Chance](docs/MODEL_3_SCORING.md) | Chance the acting team takes a shot or scores within the next ten events. Each team's value is timestamped. The goal estimate multiplies shot chance by 44/310 and is unvalidated. |

## Run the models

Use Python 3.11+ and the checked-in event table. No GPU, video download or Hugging Face login is needed for these commands. Select `main` explicitly when cloning the team repository.

```bash
git clone --branch main https://github.com/sbalagan22/Soccer-Forecast.git
cd Soccer-Forecast
python -m venv .venv
source .venv/bin/activate  # PowerShell uses .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest
mkdir -p jobs/demo
cp data/shared/events.csv jobs/demo/
python -m models.win jobs/demo
python -m models.next jobs/demo
python -m models.shot jobs/demo
```

Each command validates and writes one JSON file in `jobs/demo/predictions/`. See the [shared formats](docs/ARCHITECTURE.md). Next Move also produces `next_report.json` with accuracy by outcome.

## Play both halves

Use Node.js 24 and npm. Follow the [video and optional tracking setup](web/README.md) to put the two original panorama videos in `web/public/half1.mp4` and `web/public/half2.mp4` (13.4 GB total, dataset access required). Keep the original timestamps. The second stream starts one second later than the event clock.

```bash
mkdir -p web/public
cp jobs/demo/events.csv jobs/demo/predictions/{win,next,shot}.json web/public/
cd web
npm ci
npm test
npm run check
npx vite build
npm run dev
```

Open the local URL printed by Vite. Select either half and use the page's **Full screen** button to keep the forecast overlay visible. See [PowerShell setup](web/README.md) and [replay checks](web/INTEGRATION.md).

## Results and limits

Next Move and Shot Chance trained on the first half. The replay labels those predictions as training data. The following scores use only the second half of match 117092. Lower loss is better.

| Forecast | Evaluation sample | Model | Baseline |
| --- | --- | --- | --- |
| Next Move log loss | 1,055 within-half pairs | 1.409 | 1.829 from overall frequencies |
| Next Move top-1 / top-3 | Same pairs | 65.2% / 82.2% | 36.3% / 77.1% |
| Shot Chance Brier score | 1,056 events, 80 positives across 11 shot episodes | 0.0675 | 0.0703 from the first-half rate |

Shot windows overlap. The [shot evaluation](https://github.com/sbalagan22/Soccer-Forecast/pull/1) found a small improvement and substantial differences between teams. Run `python -m models.shot.report jobs/demo` from the repository root to reproduce it.

In a [separate frozen evaluation](models/next/RESULTS.md), Next Move placed the correct class and team in its top three on 85.6% of 2,104 pairs in one unseen annotated match. Top-1 was 65.1% overall and only 9.2% on the 412 outcomes other than Pass and Drive. See [training and inference](models/next/FROZEN.md) for the exact split and commands.

## Rebuilding `events.csv` (data prep only)

Needs `bas/117092/` and `gsr/117092/` from the dataset (accept its conditions on Hugging Face first):

```bash
hf auth login
hf download atomscott/soccertrack-v2 --repo-type dataset \
  --include "bas/117092/*" "gsr/117092/*" --local-dir data/soccertrack
python -m data_prep      # writes data/shared/events.csv and ATTRIBUTION.md, prints a report
```

Never edit `events.csv` by hand, and never commit anything under `data/soccertrack/`.

## Data credit

[SoccerTrack v2](https://huggingface.co/datasets/atomscott/soccertrack-v2), CC BY 4.0. See [attribution and transformations](data/shared/ATTRIBUTION.md).
