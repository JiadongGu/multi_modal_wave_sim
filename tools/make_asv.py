"""Write the standard boat's USD files (light and full) and say what is in them. The tasks do this by themselves on first use.

    PYTHONPATH=usv_core:usv_lab python3 tools/make_asv.py [--out FOLDER]        # default ~/.cache/usv_lab; no Isaac needed
"""

import argparse
import shutil
from pathlib import Path

from usv_lab import asv, asv_mesh

ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path)
args = ap.parse_args()
for full in (False, True):
    path = Path(asv.asv_usd(full))
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        path = Path(shutil.copy(path, args.out / f"asv_{'full' if full else 'light'}.usda"))
    parts = asv_mesh.build(full).list
    print(f"{path}: {path.stat().st_size / 1e6:.1f} MB, {len(parts)} parts, {sum(len(p[3]) for p in parts):,} triangles")
for name, (place, down, heading) in asv.SENSORS.items():
    print(f"{name:11s} {place} m from midship on the waterline, {down:g} deg down, heading {heading:g} deg")
