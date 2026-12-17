"""One-screen overview of the pipeline: running processes, chain steps, download progress, built days, problems."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import date, datetime, timedelta

from acras_v2.api import RawCache
from acras_v2.config import CONFIGS, DATA, FRAMES, LABELS

LOGS = DATA / "logs"


def _processes() -> list[str]:
    """Command lines of the running pipeline processes (Windows: PowerShell; elsewhere: ps)."""
    try:
        if sys.platform == "win32":
            cmd = [
                "powershell", "-NoProfile", "-Command",
                "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*acras_v2.cli*' -and "
                "$_.Name -eq 'python.exe' } | ForEach-Object { $_.CommandLine }",
            ]  # fmt: skip
        else:
            cmd = ["ps", "-eo", "pid,lstart,args"]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ["(could not list processes)"]
    seen, rows = set(), []
    for line in out.splitlines():
        m = re.search(r"acras_v2\.cli (.*)$", line)
        args = m.group(1).strip() if m else ""
        if m and args not in seen and args != "status":  # uv starts a launcher and the interpreter: show once
            seen.add(args)
            rows.append(args if len(args) < 100 else args[:97] + "...")
    return rows


def _tail(path, n: int) -> list[str]:
    if not path.exists():
        return []
    return path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:]


def _last_match(path, pattern: str) -> str | None:
    for line in reversed(_tail(path, 5000)):
        if re.search(pattern, line):
            return line
    return None


def status() -> str:
    cache = RawCache()
    out = ["== Running", *(f"  {p}" for p in _processes() or ["  (no pipeline process)"])]

    out += ["", "== Chain (data/v2/logs/chain.stdout)"] + [f"  {x}" for x in _tail(LOGS / "chain.stdout", 4)]

    out += ["", "== Downloads (latest progress line)"]
    for name in ("sonic", "flights_night", "flights_day", "flights_split"):
        line = _last_match(LOGS / f"{name}.stdout", r"(sonic|flights): \d+/\d+")
        if line:
            out.append(f"  {line.split('download: ')[-1]}  [at {line[11:19]}]")

    split_path = CONFIGS / "splits.json"
    if split_path.exists():
        split = json.loads(split_path.read_text(encoding="utf-8"))
        days = sorted(split["test"] + split["train"])
        stations = ("ACRAS1-8", "ACRAS2-8")
        sonic = sum(
            cache.sonic(s, date.fromisoformat(d), h).exists() for d in days for s in stations for h in range(24)
        )
        built = sum(all((FRAMES / s / f"{d}_valid.npy").exists() and (LABELS / s / f"{d}.parquet").exists()
                        for s in stations) for d in days)  # fmt: skip
        out += ["", "== Split days (resources/splits.json)",
                f"  SONIC hours cached: {sonic} / {len(days) * 48}",
                f"  days built (frames + labels, both stations): {built} / {len(days)}"]  # fmt: skip

    first, last = date(2025, 8, 8), date.today() - timedelta(days=1)
    n_days = (last - first).days + 1
    flights = sum(1 for _ in (cache.root / "flights").glob("*/*.json.gz")) if (cache.root / "flights").exists() else 0
    out += ["", f"== Flight hours cached: {flights} / {n_days * 24} (whole period)"]

    since = (datetime.now() - timedelta(hours=2)).strftime("%Y-%m-%d %H:%M:%S")
    problems = []
    for f in sorted(LOGS.glob("*.stdout")):
        for line in _tail(f, 2000):
            recent = line[:19] >= since if re.match(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d", line) else True
            if recent and re.search(r" 429 on|WARNING|ERROR|Traceback|FAILED", line):
                problems.append(f"  {f.name}: {line[:150]}")
    out += ["", "== Problems in the logs, last 2 hours (latest 5)", *(problems[-5:] or ["  none"])]
    return "\n".join(out)
