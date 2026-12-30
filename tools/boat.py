"""Look at and check boats: the files that say what boat the tasks run with (docs/BOATS.md).

    python tools/boat.py list               the boats in boats/
    python tools/boat.py show catamaran     the file, with everything left out filled in
    python tools/boat.py check my_boat.yaml does it float, how deep, how level, how fast, and how far to trust that
    python tools/boat.py refresh            after a change of the table: rewrite the comments in boats/ and the table in the guide

Needs neither Isaac nor a graphics card (a USD model needs Isaac's Python). Exit code 0: fine, 1: something is wrong.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "usv_core"))
from usv_core import boatfile as bf  # noqa: E402

GUIDE = ROOT / "docs" / "BOATS.md"


def settings() -> str:
    """Every setting as a table for the guide."""
    out = ["| Setting | Left out | What it means | What reads it |", "|---|---|---|---|"]
    for r in bf.TABLE.values():
        out.append(f"| `{r.name}` | {'has to be given' if r.default is None else bf.show_value(r.default)} | "
                   f"{'PLANNED, refused. ' if r.state == bf.PLANNED else ''}{r.full}{f' [{r.unit}]' if r.unit else ''} | {r.reads} |")
    return "\n".join(out)


def guide(text: str) -> str:
    head, tail = "<!-- settings: written by tools/boat.py refresh -->", "<!-- end settings -->"
    before, rest = text.split(head)
    return f"{before}{head}\n{settings()}\n{tail}{rest.split(tail)[1]}"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["list", "show", "check", "refresh"])
    p.add_argument("name", nargs="?", help="a boat of boats/, or a file")
    a = p.parse_args(argv)
    if a.what in ("show", "check") and not a.name:
        print(f"{a.what} what? For example: python tools/boat.py {a.what} catamaran")
        return 1
    try:
        if a.what == "list":
            for n in bf.names():
                print(f"{n:<14}{bf.load(n).about}")
        elif a.what == "show":
            print(bf.to_yaml(bf.load(a.name)), end="")
        elif a.what == "check":
            text, fine = bf.check(bf.load(a.name))
            print(text)
            return 0 if fine else 1
        else:
            for n in bf.names():
                (bf.FOLDER / f"{n}.yaml").write_text(bf.to_yaml(bf.load(n)))
            GUIDE.write_text(guide(GUIDE.read_text()))
    except bf.BoatError as e:
        print(e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
