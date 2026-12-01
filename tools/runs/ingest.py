"""Turn an older batch folder (run.sh + done.txt + <name>.log, as used before the queue runner) into run folders.

    python3 tools/runs/ingest.py ~/bench/night1 --date 2026-11-30 [--root ~/runs]

done.txt lines look like "23:00:11 start NAME" / "23:00:24 end NAME rc=0". Each NAME.log is parsed with
runfmt.parse_line; PNGs in a folder named like the run's --out (or NAME/) are copied into media/. Runs that already
exist (same id) are skipped, so it is safe to run again.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runfmt  # noqa: E402

KIND_BY_PREFIX = (("T_train", "train"), ("E_", "eval"), ("D_", "diag"), ("E6", "bench"), ("B5", "bench"),
                  ("D4", "bench"), ("bench", "bench"), ("R_smoke", "smoke"), ("smoke", "smoke"), ("", "check"))


def kind_of(name: str) -> str:
    return next(kind for prefix, kind in KIND_BY_PREFIX if name.startswith(prefix))


def ingest(batch: Path, date: str, root: Path) -> list[str]:
    done = (batch / "done.txt").read_text().splitlines() if (batch / "done.txt").exists() else []
    starts, ends = {}, {}
    for line in done:
        m = re.match(r"(\d\d:\d\d:\d\d) (start|end) (\S+)(?: rc=(-?\d+))?", line)
        if m:
            (starts if m.group(2) == "start" else ends)[m.group(3)] = (m.group(1), m.group(4))
    made = []
    for name, (t_start, _) in starts.items():
        log = batch / f"{name}.log"
        run_id = f"{date.replace('-', '')}-{t_start.replace(':', '')}_{kind_of(name)}_{runfmt.slug(name)}"
        if (root / run_id).exists() or not log.exists():
            continue
        run = runfmt.Run.create(name, kind_of(name), "", [], {"imported_from": str(batch)}, root=root, run_id=run_id)
        run.meta["started"] = run.meta["queued"] = f"{date}T{t_start}"
        for i, line in enumerate(log.read_text(errors="replace").replace("\r", "\n").splitlines()):
            run.log(line)
            run.ingest(line, float(i))
        end = ends.get(name)
        if end is None:
            run.meta["status"] = "crashed"
            run.meta["ended"] = None
            run.save()
        else:
            run.finish(int(end[1] or 0))
            run.meta["ended"] = f"{date}T{end[0]}"
            run.save()
        for folder in (batch / name, batch / name.lower()):
            if folder.is_dir():
                for png in sorted(folder.glob("*.png"))[:20]:
                    shutil.copy2(png, run.path / "media" / png.name)
        made.append(run_id)
    return made


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("batch")
    p.add_argument("--date", required=True, help="the batch's date, YYYY-MM-DD (done.txt only has times)")
    p.add_argument("--root", default=str(runfmt.ROOT))
    args = p.parse_args()
    made = ingest(Path(args.batch).expanduser(), args.date, Path(args.root).expanduser())
    print(f"ingested {len(made)} runs from {args.batch}")


if __name__ == "__main__":
    main()
