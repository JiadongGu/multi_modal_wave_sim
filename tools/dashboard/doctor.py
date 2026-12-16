"""Setup doctor: is this machine ready to run the USV tasks in Isaac Lab? Step 1 of the Launch wizard, or on its own:

    python3 tools/dashboard/doctor.py [--isaaclab ~/IsaacLab] [--json]

Each check reports ok / warn / fail with the exact fix. These are the things that went wrong installing on the lab:
driver below Isaac Lab 3.0's minimum (needs the cu128 patch), conda left active, usv_core / usv_lab not installed
into Isaac Lab's own Python, MoviePy 2 breaking --video, no GPU memory free. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def sh(cmd: list[str], timeout: float = 30.0) -> tuple[int, str]:
    if shutil.which(cmd[0]) is None and not Path(cmd[0]).exists():
        return 127, f"{cmd[0]} not found"
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return out.returncode, (out.stdout + out.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        return 1, str(e)


def check(name, status, detail, fix=""):
    return {"name": name, "status": status, "detail": detail, "fix": fix}


def run_checks(isaaclab: Path, repo: Path = REPO, deep: bool = True) -> list[dict]:
    isaaclab = Path(isaaclab).expanduser()
    out = []
    lab_sh, py = isaaclab / "isaaclab.sh", isaaclab / "_isaac_sim" / "python.sh"
    if not lab_sh.exists():
        out.append(check("Isaac Lab", "fail", f"no isaaclab.sh in {isaaclab}",
                         "Install Isaac Lab 3.0 (github.com/isaac-sim/IsaacLab) or pass --isaaclab <path>"))
        return out
    out.append(check("Isaac Lab", "ok", f"found at {isaaclab}"))
    out.append(check("Isaac Sim link", "ok" if py.exists() else "fail",
                     "_isaac_sim/python.sh present" if py.exists() else "_isaac_sim is not linked",
                     "" if py.exists() else f"ln -s <isaac-sim install> {isaaclab}/_isaac_sim"))
    rc, smi = sh(["nvidia-smi", "--query-gpu=name,driver_version,memory.used,memory.total", "--format=csv,noheader,nounits"])
    if rc == 0 and smi:
        name, drv, used, total = [x.strip() for x in smi.splitlines()[0].split(",")]
        major = int(drv.split(".")[0])
        patch = isaaclab / "source" / "isaaclab" / "isaaclab" / "cli" / "commands" / "install.py"
        patched = patch.exists() and 'cuda_tag = "cu128"' in patch.read_text()
        if major >= 580:
            out.append(check("NVIDIA driver", "ok", f"{name}, driver {drv}"))
        elif patched:
            out.append(check("NVIDIA driver", "warn", f"{name}, driver {drv} (< 580); cu128 patch present, works",
                             "Ask the admin for driver >= 580 when convenient"))
        else:
            out.append(check("NVIDIA driver", "fail", f"driver {drv} is below Isaac Lab 3.0's 580 and the cu128 patch is missing",
                             f'Set cuda_tag = "cu128" in {patch}, then ./isaaclab.sh --install'))
        free = (float(total) - float(used)) / 1024
        out.append(check("GPU memory free", "ok" if free > 8 else "warn", f"{free:.1f} GB of {float(total) / 1024:.0f} GB",
                         "" if free > 8 else "Close other GPU jobs (nvidia-smi) before large runs"))
    else:
        out.append(check("NVIDIA driver", "fail", "nvidia-smi not available", "Install the NVIDIA driver"))
    conda = os.environ.get("CONDA_PREFIX")
    out.append(check("conda", "warn" if conda else "ok", f"active: {conda}" if conda else "not active",
                     "Run `conda deactivate` first: isaaclab.sh refuses to run inside conda" if conda else ""))
    if deep and py.exists():
        code = ("import importlib, json\nr = {}\nfor m in ('usv_core', 'usv_lab', 'skrl', 'moviepy', 'tensorboard'):\n"
                "    try:\n        mod = importlib.import_module(m); r[m] = getattr(mod, '__version__', '') or getattr(mod, '__file__', '')\n"
                "    except Exception as e:\n        r[m] = 'MISSING: ' + type(e).__name__\nprint('DOCTOR ' + json.dumps(r))")
        rc, text = sh([str(py), "-c", code], timeout=120)
        found = re.search(r"DOCTOR (\{.*\})", text)
        mods = json.loads(found.group(1)) if found else {}
        for m, fix in (("usv_core", f"{py} -m pip install -e {repo}/usv_core"),
                       ("usv_lab", f"{py} -m pip install -e {repo}/usv_lab"),
                       ("skrl", f"{py} -m pip install skrl"),
                       ("tensorboard", f"{py} -m pip install tensorboard")):
            v = mods.get(m, "MISSING: no answer from Isaac Lab's Python")
            out.append(check(f"{m} in Isaac Lab's Python", "fail" if v.startswith("MISSING") else "ok", v, fix if v.startswith("MISSING") else ""))
        mv = mods.get("moviepy", "MISSING")
        if mv.startswith("MISSING"):
            out.append(check("moviepy (for --video)", "warn", "not installed", f'{py} -m pip install "moviepy<2"'))
        elif mv.startswith("2"):
            out.append(check("moviepy (for --video)", "fail", f"{mv}: gymnasium's recorder needs < 2", f'{py} -m pip install "moviepy<2"'))
        else:
            out.append(check("moviepy (for --video)", "ok", mv))
    init = repo / "usv_lab" / "usv_lab" / "tasks" / "__init__.py"
    tasks = re.findall(r'id="([^"]+)"', init.read_text()) if init.exists() else []
    out.append(check("USV tasks", "ok" if tasks else "fail", ", ".join(tasks) or "none registered",
                     "" if tasks else f"Check {init}"))
    free_disk = shutil.disk_usage(Path.home()).free / 2**30
    out.append(check("Disk free", "ok" if free_disk > 20 else "warn", f"{free_disk:.0f} GB in {Path.home()}",
                     "" if free_disk > 20 else "Clear old logs/videos (~/IsaacLab/logs)"))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--isaaclab", default="~/IsaacLab")
    p.add_argument("--json", action="store_true")
    p.add_argument("--quick", action="store_true", help="skip the import checks inside Isaac Lab's Python")
    args = p.parse_args()
    results = run_checks(Path(args.isaaclab), deep=not args.quick)
    if args.json:
        print(json.dumps(results, indent=1))
        return
    mark = {"ok": "ok  ", "warn": "WARN", "fail": "FAIL"}
    for r in results:
        print(f"{mark[r['status']]}  {r['name']:28s} {r['detail']}")
        if r["fix"]:
            print(f"      fix: {r['fix']}")
    bad = sum(r["status"] == "fail" for r in results)
    print(f"\n{'READY' if not bad else f'{bad} problem(s) to fix'}")


if __name__ == "__main__":
    main()
