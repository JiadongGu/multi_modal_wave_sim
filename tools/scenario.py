"""Look at, check and explain scenarios: the files that say what world a test runs in (docs/SCENARIOS.md).

    python tools/scenario.py list                 the ready-made ones
    python tools/scenario.py show coastal_breeze  the file, and what it adds up to
    python tools/scenario.py check my.yaml        what is wrong with it, where, and the nearest right thing
    python tools/scenario.py explain gusts        one setting (or everything that matches the word)
    python tools/scenario.py schema               JSON Schema, for editors and agents
    python tools/scenario.py refresh              after a change of the table: rewrite the comments in scenarios/ and the tables in the guide

Plain text, needs neither Isaac nor a graphics card. Exit code 0: fine, 1: something is wrong.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "usv_core"))
from usv_core import scenario as sc  # noqa: E402

GUIDE = ROOT / "docs" / "SCENARIOS.md"


def rows(group):
    return [r for r in sc.TABLE.values() if r.group == group]


def ready() -> str:
    """The ready-made scenarios as a table for the guide."""
    out = ["| Name | What it is for | What it adds up to |", "|---|---|---|"]
    return "\n".join(out + [f"| `{n}` | {s.about} | {sc.summary(s)} |" for n in sc.names() for s in [sc.load(n)]])


def settings() -> str:
    """Every setting as tables for the guide."""
    out = []
    for g, title in sc.GROUPS.items():
        out += [f"### {g}: {title}", "", "| Setting | Allowed | Left out | What it means | What reads it | State |", "|---|---|---|---|---|---|"]
        for r in rows(g):
            may = sc.allowed(r) + ("; pair" if r.span else "")
            out.append(f"| `{r.key}` | {may} | {sc.show_value(r.default)} | {r.full} | {r.reads} | {r.state} |")
        out.append("")
    return "\n".join(out).rstrip()


def guide(text: str) -> str:
    """The guide with its two generated parts written again."""
    for name, made in (("ready", ready()), ("settings", settings())):
        head, tail = f"<!-- {name}: written by tools/scenario.py refresh -->", f"<!-- end {name} -->"
        before, rest = text.split(head)
        text = f"{before}{head}\n{made}\n{tail}{rest.split(tail)[1]}"
    return text


def explain(word: str) -> int:
    w = word.lower()
    hits = [r for r in sc.TABLE.values() if w in (r.name, r.key, r.group)] or [
        r for r in sc.TABLE.values() if w.rstrip("s") in f"{r.name} {r.full}".lower()]
    if not hits:
        print(f"Nothing about {word}.{sc._nearest(word, [r.key for r in sc.TABLE.values()] + list(sc.GROUPS))}")
        return 1
    for r in hits:
        print(f"{r.name}  ({r.state}{'' if r.state == sc.WORKS else ': not simulated yet, leave it at its default'})\n  {r.full}\n  Allowed: {sc.allowed(r)}"
              f"{', or a pair [low, high]' if r.span else ''}. Left out: {sc.show_value(r.default)}.\n  Read by: {r.reads}.\n")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["list", "show", "check", "explain", "schema", "refresh"])
    p.add_argument("name", nargs="?", help="a scenario, a file, or the setting to explain")
    a = p.parse_args(argv)
    if a.what in ("show", "check", "explain") and not a.name:
        print(f"{a.what} what? For example: python tools/scenario.py {a.what} {'gust_share' if a.what == 'explain' else 'coastal_breeze'}")
        return 1
    try:
        if a.what == "list":
            for n in sc.names():
                s = sc.load(n)
                print(f"{n:<18}{s.about}\n{'':<18}{sc.summary(s)}")
        elif a.what == "show":
            s = sc.load(a.name)
            print("\n".join([f"{sc.to_yaml(s)}\n# It adds up to: {sc.summary(s)}", *(f"# Note: {n}" for n in sc.notes(s))]))
        elif a.what == "check":
            s = sc.load(a.name)
            print("\n".join([f"{a.name}: fine. {sc.summary(s)}", *(f"  Note: {n}" for n in sc.notes(s))]))
        elif a.what == "explain":
            return explain(a.name)
        elif a.what == "schema":
            print(json.dumps(sc.schema(), indent=1, ensure_ascii=False))
        else:
            for n in sc.names():
                (sc.FOLDER / f"{n}.yaml").write_text(sc.to_yaml(sc.load(n)))
            GUIDE.write_text(guide(GUIDE.read_text()))
    except sc.ScenarioError as e:
        print(e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
