# Data run — runbook

How to download the ACRAS dataset on a laptop (plan Task 19, steps 1–3).
Later steps (calibration, labels, dataset, training) are added when their code lands.

## Rules

- **Your own key.** Credentials are personal (terms of use). Never share the key or the downloaded data.
- **Not in a cloud folder.** Clone outside Desktop/Documents/iCloud/Dropbox — the data must not be uploaded.
- **Nothing in git.** `data/`, `.env` and `logs/` are gitignored; keep it that way.
- **Everything that needs data runs on this laptop** (download, labels, dataset, training, evaluation): data files are never copied to another machine.
- **One download at a time per key.** Don't run two `acras download-*` commands in parallel with the same key.

## 1. Setup (once)

```bash
git clone -b aaduval/foundation https://github.com/aaduval/ml-project-2.git ~/Developer/ml-project-2
cd ~/Developer/ml-project-2
curl -LsSf https://astral.sh/uv/install.sh | sh   # if uv is missing
uv sync
printf 'ACRAS_API_KEY=<your key>\n' > .env
uv run pytest -q                                  # expect all tests to pass
```

Disk: ≈ 6 GB free needed. Check `df -h .`.

## 2. Dress rehearsal (≈ 5 min)

```bash
uv run acras download-flights --start 2025-08-13 --end 2025-08-14
uv run acras build-passes
duckdb -c "SELECT station, count(*) FROM 'data/interim/passes.parquet' WHERE cls='PROP' AND airborne AND min_slant_km<=3 GROUP BY 1"
```

(`brew install duckdb` if the command is missing.) Expect a handful of PROP passes per station (≈ 8–10 per day over both stations).
`data/raw/flights/_done.txt` should have 24 lines. If anything fails here, stop and report.

## 3. Overnight download (several hours)

Plug the laptop in. `caffeinate -i` keeps it awake; the log goes to `logs/download.log`.

```bash
mkdir -p logs
caffeinate -i bash -c '
set -o pipefail
for r in "2025-08-11 2025-09-01" "2026-01-12 2026-02-16" "2026-07-13 2026-07-27" \
         "2025-12-16 2025-12-17" "2026-02-21 2026-02-22" "2026-07-29 2026-07-30" "2026-08-01 2026-08-02"; do
  set -- $r
  uv run acras download-flights --start "$1" --end "$2" && uv run acras download-meteo --start "$1" --end "$2" || exit 1
done
uv run acras build-passes && uv run acras plan-slots && uv run acras download-sound && uv run acras download-eval
' 2>&1 | tee -a logs/download.log
```

What it does: flights + meteo for the 10 study weeks and the 4 eval days (≈ 2–3 GB transfer), then passes,
slot planning (refuses to run if any study day's flights are incomplete), the planned sound slots, and the
eval + validation days of sound. Sound on disk ≈ 4.5–5.5 GB.

**Every command resumes.** If the chain stops (a unit failed, the laptop slept, a traceback), run the same
block again: finished hours/days/slots are skipped. A command exits 1 when some units failed after
retries — rerunning retries only those. A `401`/`403` (bad key) stops immediately: check `.env`.

## 4. Morning checks

```bash
grep -c " ERROR " logs/download.log        # failed units (0 is ideal; rerun step 3 if not)
du -sh data/raw/*                           # flights, meteo, sound sizes
uv run acras quality; echo "exit $?"        # quality gate on eval/validation days
```

- `quality` exit 0: done.
- `quality` exit 1: it lists eval/validation station-days that are faulty (Tannay electrical fault, still fading
  Jul–Sep 2026) or incomplete. Follow plan Task 19 step 3 (replace the day in `src/acras/config.py`, rerun
  `uv run acras download-eval && uv run acras quality`), and tell the team which days changed — one person
  commits the config change.

## Known limits

- A malformed `Retry-After` header or a response cut inside a multi-byte character can still end a command
  with a traceback. Rare; rerunning the same command resumes.
- If `download-flights` is rerun after `build-passes`, rerun `build-passes` before `plan-slots`.
