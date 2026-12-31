"""One readable file says what world a test runs in; everything in the simulator that depends on the weather reads it.

    s = load("coastal_breeze")              # scenarios/coastal_breeze.yaml, or a path to a file of your own
    s.wind.speed_ms, s.boat.raised_bow      # numbers, words, True / False, or a pair (low, high): one draw per world
    text = to_yaml(s)                       # the same file again, with its comments

TABLE is the only place that knows the settings: the file's comments, docs/SCENARIOS.md, the checks and the JSON Schema all come from it.
To add one: a row here, code that reads it, `python tools/scenario.py refresh`. A row whose code does not exist yet is PLANNED: a file
that sets it to anything but its default is refused, so nobody believes it rained when it did not.
"""

from __future__ import annotations

import difflib
import math
from dataclasses import dataclass, field, make_dataclass
from decimal import Decimal
from pathlib import Path

import torch

from .weather import fetch_sea, period_of, profile, span

FOLDER = Path(__file__).resolve().parents[2] / "scenarios"
WORKS, PLANNED = "WORKS", "PLANNED"
AGREE = 1.5                                         # a height or period set by hand may differ from what the wind makes by this factor
STEEPEST = 1.0 / 15.0                               # height / length of the waves: beyond this real ones break and ours do not (seastate.py)
FOG_KM, FOG_WIND = 1.0, 10.0


@dataclass(frozen=True)
class Row:
    """One setting. low, high: the allowed numbers, None if it only takes words. words: what may stand there instead of a number.
    span: may be a pair [low, high]. means goes into the files, so it is short; more follows it in the guide and in `explain`."""
    name: str
    default: object
    means: str
    reads: str
    unit: str = ""
    low: float | None = None
    high: float | None = None
    words: tuple[str, ...] = ()
    span: bool = False
    state: str = WORKS
    more: str = ""

    @property
    def full(self) -> str:
        """means and more, as sentences."""
        return f"{self.means[0].upper()}{self.means[1:]}. {self.more}".strip()

    @property
    def group(self) -> str:
        return self.name.split(".")[0]

    @property
    def key(self) -> str:
        return self.name.split(".")[1]

    @property
    def switch(self) -> bool:
        return isinstance(self.default, bool)


GROUPS = {
    "wind": "comes first: waves, gusts and flying spray follow from it",
    "sea": "the waves; left alone, the ones this wind raises",
    "water": "the water as a whole",
    "air": "what is in the air",
    "sky": "the light",
    "boat": "our standard boat, 6 m long, and what it carries",
    "spray": "what flies when the bow hits a wave",
    "run": "the test itself",
}
_ANGLE = dict(unit="degrees", low=-180.0, high=180.0, span=True)
TABLE = {r.name: r for r in [
    Row("wind.speed_ms", 0.0, "mean wind 10 m above the water (12 = 23 knots)", "waves, gusts, push on the boat, spray, wind sensor",
        "m/s", 0.0, 35.0, span=True, more="8 is a fresh day, 14 rough for a small boat, 20 a gale, 27 a storm."),
    Row("wind.from_deg", 0.0, "where it comes from: 0 ahead, 90 right, 180 behind, -90 left",
        "waves, push on the boat, spray, wind sensor", more="Counted from the way the boat points at the start.", **_ANGLE),
    Row("wind.gust_share", 0.12, "how gusty: 0 steady, 0.12 open sea, 0.2 rough coast", "push on the boat, spray, wind sensor",
        "", 0.0, 0.3, span=True, more="It is the usual swing around the mean, as a share of it: at 0.12 gusts reach about 1.3 times the mean."),
    Row("sea.fetch_km", 20.0, "open water the wind has crossed: 5-50 at a coast, 100+ at sea", "waves", "km", 2.0, 1000.0, span=True,
        more="More of it makes higher and longer waves. If height_m is a number, that number only has to fit it."),
    Row("sea.height_m", "from_wind", "height of the larger waves; from_wind: worked out", "waves", "m", 0.0, 6.0, ("from_wind",), span=True,
        more="From the bottom to the top, the mean of the highest third (\"significant height\"). A number has to fit the wind within a factor of 1.5."),
    Row("sea.period_s", "from_wind", "time between two larger waves; from_wind: worked out", "waves", "s", 1.0, 20.0, ("from_wind",), span=True,
        more="A number needs a number for height_m too."),
    Row("sea.from_deg", "with_wind", "where the waves come from; with_wind: as the wind", "waves", words=("with_wind",),
        more="Counted like the wind.", **_ANGLE),
    Row("sea.swell", False, "yes: old waves from far away, whatever the wind", "waves", more="They need numbers for height_m and period_s."),
    Row("water.current_ms", 0.0, "steady current that carries boat and waves along", "forces of the water, waves, spray", "m/s", 0.0, 3.0,
        span=True, more="Scripted traffic boats ignore it."),
    Row("water.current_to_deg", 0.0, "where the current goes TO: 0 ahead, 90 right", "forces of the water, waves, spray",
        more="The wind says where it comes from, a current where it goes: that is how sailors say it.", **_ANGLE),
    Row("air.rain_mm_h", 0.0, "rain: 2 light, 10 heavy, 50 a cloudburst", "the boat's camera", "mm/h", 0.0, 50.0, span=True,
        more="Drops on the glass, streaks in the air, a dull sea, and haze: one sees about 7 km at 5, 4 km at 10, 1.3 km at 50. "
             "The lidar does not know of it yet."),
    Row("air.visibility_km", 50.0, "how far one can see; under 1 is fog", "the boat's camera", "km", 0.05, 50.0, span=True,
        more="A thing at this distance has 2 % of its contrast left. Rain takes its own share on top. The lidar does not know of it yet."),
    Row("sky.clouds_share", 0.0, "share of the sky under cloud, 0 to 1", "the boat's camera", "", 0.0, 1.0, span=True,
        more="With a pair, each world has its own sky; boats, buoys and quays are lit as under the middle of the pair."),
    Row("sky.sun_height_deg", 30.0, "height of the sun, one for all worlds: 0 horizon, 90 overhead", "the boat's camera", "degrees", 0.0, 90.0, span=True,
        more="A pair is one draw for the whole run."),
    Row("sky.sun_from_deg", 0.0, "where the sun stands, one for all worlds, counted like the wind", "the boat's camera",
        more="A pair is one draw for the whole run.", **_ANGLE),
    Row("boat.raised_bow", False, "yes: high bow, as drawn; no: the old low one", "forces of the water, spray",
        more="Every policy up to December 2026 was trained with the low one."),
    Row("boat.camera", "off", "off, training (small pictures) or video (1280 x 720)", "the boat's camera", words=("off", "training", "video"),
        more="It shows this scenario's sea, sky, sun, haze, rain and spray. video is for at most 16 boats."),
    Row("boat.lidar", True, "laser scanner that measures distances", "the boat's lidar"),
    Row("boat.wind_sensor", False, "yes: the policy also gets the wind the boat feels", "what the policy sees",
        more="Two more numbers in what it sees, so a policy trained without them cannot run with it."),
    Row("spray.detail", "off", "water thrown up by the bow: off, training or video", "lidar, camera", words=("off", "training", "video"),
        more="training has fewer, larger puffs, video the full detail. Beside a camera it is off or the same word as boat.camera."),
    Row("run.length_s", "task", "length of one run; task: as long as the task takes", "end of a run", "s", 1.0, 3600.0, ("task",)),
    Row("run.seed", 0, "same number, same wind and waves again", "wind, waves, spray, task", "", 0, 2**31 - 1),
    Row("run.weather_changes", False, "yes: wind and waves change during a run", "wind, waves", state=PLANNED),
]}


def _group(name: str) -> type:
    return make_dataclass(name.capitalize(), [(r.key, object, r.default) for r in TABLE.values() if r.group == name], frozen=True,
                          module=__name__)


Wind, Sea, Water, Air, Sky, Boat, Spray, Run = (_group(g) for g in ("wind", "sea", "water", "air", "sky", "boat", "spray", "run"))


@dataclass(frozen=True)
class Scenario:
    """Checked however it is made, from a file or in Python: a wrong, contradictory or PLANNED setting raises ScenarioError."""

    about: str = ""
    wind: Wind = field(default_factory=Wind)
    sea: Sea = field(default_factory=Sea)
    water: Water = field(default_factory=Water)
    air: Air = field(default_factory=Air)
    sky: Sky = field(default_factory=Sky)
    boat: Boat = field(default_factory=Boat)
    spray: Spray = field(default_factory=Spray)
    run: Run = field(default_factory=Run)

    def __post_init__(self) -> None:
        bad, put = [], lambda k, v: object.__setattr__(self, k, v)
        put("about", " ".join(str(self.about).split()))
        for g in GROUPS:
            kind, given, values = globals()[g.capitalize()], getattr(self, g), {}
            if not isinstance(given, kind):
                raise ScenarioError([f"{g}: give a {kind.__name__}(...), not {given!r}."])
            for r in TABLE.values():
                if r.group == g:
                    values[r.key], wrong = _value(r, getattr(given, r.key))
                    if wrong:
                        bad.append(f"{r.name}: {wrong}")
            put(g, kind(**values))
        bad += contradictions(self) + [
            f"{r.name}: {show_value(self.get(r.name))} is PLANNED, not simulated yet: nothing would happen. Leave it at {show_value(r.default)}."
            for r in TABLE.values() if r.state == PLANNED and self.get(r.name) != r.default]
        if bad:
            raise ScenarioError(bad)

    def get(self, name: str):
        group, key = name.split(".")
        return getattr(getattr(self, group), key)


class ScenarioError(ValueError):
    """problems: one sentence each, with the place in front."""

    def __init__(self, problems: list[str], where: str = "scenario") -> None:
        self.problems = problems
        super().__init__(f"{where}: {len(problems)} thing{'s' * (len(problems) > 1)} to change\n" + "\n".join(f"  - {p}" for p in problems))


# ---- reading

def _nearest(word: str, words) -> str:
    hit = difflib.get_close_matches(str(word), [str(w) for w in words], 1, 0.4)
    return f" Did you mean {hit[0]}?" if hit else f" It may be: {', '.join(map(str, words))}."


def _num(v) -> str:
    """Digits that read back as exactly this number. No exponent: YAML takes 1e-05 for a word."""
    return repr(int(v)) if float(v).is_integer() else format(Decimal(repr(float(v))), "f")


def allowed(r: Row) -> str:
    """What may stand there, in words."""
    if r.switch:
        return "yes or no"
    parts = [] if r.low is None else [f"{_num(r.low)} to {_num(r.high)} {r.unit}".rstrip()]
    return " or ".join(parts + ([", ".join(r.words)] if r.words else []))


def _value(r: Row, v) -> tuple[object, str | None]:
    """(value as the simulator wants it, what is wrong with it)."""
    if r.switch:
        return (v, None) if isinstance(v, bool) else (r.default, f"{v!r} is neither yes nor no.")
    if v is False and "off" in r.words:                                   # YAML reads a bare off as no
        return "off", None
    if isinstance(v, str) and v in r.words:
        return v, None
    if r.low is None:
        return r.default, f"{v!r} is not a choice.{_nearest(v, r.words)}"
    pair = isinstance(v, (list, tuple))
    if pair and not r.span:
        return r.default, "takes one value, not a pair."
    if pair and len(v) != 2:
        return r.default, f"a pair is [low, high], not {len(v)} values."
    out = []
    for x in v if pair else [v]:
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
            lead = str(x).split()[0] if isinstance(x, str) and x.split() else ""
            try:
                return r.default, f"{x!r} is not a number alone. Write {_num(float(lead))}{f' (the unit is {r.unit})' if r.unit else ''}."
            except (ValueError, OverflowError):
                return r.default, f"{x!r} is not {allowed(r)}." + (_nearest(x, r.words) if r.words else "")
        if not r.low <= x <= r.high:
            return r.default, f"{_num(x)} is outside {allowed(r)}. The nearest is {_num(min(max(x, r.low), r.high))}."
        if isinstance(r.default, int) and x != int(x):
            return r.default, f"{_num(x)} is not a whole number. The nearest is {round(x)}."
        out.append(int(x) if isinstance(r.default, int) else float(x))
    if pair and out[0] > out[1]:
        return r.default, f"the low end comes first: [{_num(out[1])}, {_num(out[0])}]."
    return (out[0] if not pair or out[0] == out[1] else tuple(out)), None


def from_dict(data, where: str = "scenario") -> Scenario:
    """A Scenario from {group: {setting: value}}; raises ScenarioError with everything that is wrong at once."""
    bad, values, about = [], {}, ""
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ScenarioError([f"this is not a list of settings. It has groups ({', '.join(GROUPS)}) with settings under them."], where)
    for group, inside in data.items():
        if group == "about":
            about = "" if inside is None else inside
        elif group not in GROUPS:
            bad.append(f"{group}: no such group.{_nearest(group, ['about', *GROUPS])}")
        elif inside is not None and not isinstance(inside, dict):
            bad.append(f"{group}: settings go under it, one a line, like `{next(r.key for r in TABLE.values() if r.group == group)}: ...`.")
        else:
            for key, v in (inside or {}).items():
                r = TABLE.get(f"{group}.{key}")
                if r is None:
                    bad.append(f"{group}.{key}: no such setting.{_nearest(key, [x.key for x in TABLE.values() if x.group == group])}")
                    continue
                values.setdefault(group, {})[key] = v
    try:
        s = Scenario(about, **{g: globals()[g.capitalize()](**v) for g, v in values.items()})
    except ScenarioError as e:
        bad += e.problems
    if bad:
        raise ScenarioError(bad, where)
    return s


def load(name) -> Scenario:
    """A ready-made scenario by name, or a file."""
    import yaml

    path = Path(name).expanduser()
    if path.suffix not in (".yaml", ".yml"):
        path = FOLDER / f"{name}.yaml"
        if not path.exists():
            raise ScenarioError([f"no ready-made scenario of this name.{_nearest(name, names())}"], str(name))
    if not path.exists():
        raise ScenarioError(["no such file."], str(path))
    return parse(path.read_text(), path.name)


def parse(text: str, where: str = "scenario") -> Scenario:
    import yaml

    class Once(yaml.SafeLoader):
        """Plain YAML keeps the last of two equal names without a word."""

    def mapping(loader, node):
        names_ = [loader.construct_object(k, deep=True) for k, _ in node.value]
        twice = [k for i, k in enumerate(names_) if k in names_[:i]]
        if twice:
            raise ScenarioError([f"line {node.start_mark.line + 1} on: {twice[0]} stands there twice. Keep one."], where)
        return {k: loader.construct_object(v, deep=True) for k, (_, v) in zip(names_, node.value)}

    Once.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping)
    try:
        data = yaml.load(text, Once)
    except yaml.YAMLError as e:
        mark = getattr(e, "problem_mark", None)
        raise ScenarioError([f"line {mark.line + 1 if mark else '?'}: this cannot be read ({getattr(e, 'problem', e)}). "
                             "Each setting is `name: value`, two spaces in, under its group."], where) from None
    return from_dict(data, where)


def usv_bow(s: Scenario) -> str:
    """What the environment variable USV_BOW must be before usv_lab.tasks is imported, where the hull is chosen."""
    return "raised" if s.boat.raised_bow else "low"


def names() -> list[str]:
    return sorted(p.stem for p in FOLDER.glob("*.yaml"))


# ---- what cannot be true at the same time

def _corners(*values):
    """Every mix of the ends of these settings."""
    out = [()]
    for v in values:
        out = [o + (x,) for o in out for x in dict.fromkeys(span(v))]
    return out


def raised_by(wind: float, fetch_km: float) -> tuple[float, float]:
    """(height [m], period [s]) of the waves this wind raises over this fetch."""
    if wind <= 0:
        return 0.0, 0.0
    return tuple(float(v) for v in fetch_sea(torch.tensor(float(wind), dtype=torch.float64), torch.tensor(1000.0 * fetch_km, dtype=torch.float64)))


def _length(period: float) -> float:
    return 9.81 * period**2 / (2 * math.pi)


def contradictions(s: Scenario) -> list[str]:
    """One sentence for each thing that cannot be true together with another. Pairs are judged at their ends."""
    bad, sea = [], s.sea
    by_hand, period = sea.height_m != "from_wind", sea.period_s != "from_wind"
    waves = by_hand and span(sea.height_m)[1] > 0
    if period and not by_hand:
        bad.append("sea.period_s: a period set by hand needs a height_m set by hand too. Or leave both at from_wind.")
    if sea.swell and not by_hand:
        bad.append("sea.swell: these waves do not come from this wind, so give height_m and period_s.")
    if sea.swell and waves and not period:
        bad.append("sea.period_s: swell can have any period, so give one (6 to 15 is usual).")
    if not sea.swell and by_hand:
        for wind, height in _corners(s.wind.speed_ms, sea.height_m):
            low, high = (raised_by(wind, f)[0] for f in span(sea.fetch_km))
            if height == 0 and wind > 0:
                bad.append(f"sea.height_m: flat water under {_num(wind)} m/s of wind does not last. Use from_wind, or `swell: yes` to mean it.")
            elif height > 0 and wind == 0:
                bad.append(f"sea.height_m: {_num(height)} m of waves need a wind. Give one, or say `swell: yes` for old waves from far away.")
            elif height > 0 and not low / AGREE <= height <= high * AGREE:
                bad.append(f"sea.height_m: {_num(height)} m does not fit {_num(wind)} m/s of wind over {show_value(sea.fetch_km)} km, which raises "
                           f"{_about(low, high)} m. Use from_wind, change fetch_km, or say `swell: yes`.")
            else:
                continue
            break
    if waves or (not by_hand and span(s.wind.speed_ms)[1] > 0):
        for wind, fetch, height, seconds in _corners(s.wind.speed_ms, sea.fetch_km, sea.height_m, sea.period_s):
            if by_hand:
                own = height and wind and float(period_of(torch.tensor(height, dtype=torch.float64), torch.tensor(wind, dtype=torch.float64)))
                if period and own and not sea.swell and not own / AGREE <= seconds <= own * AGREE:
                    bad.append(f"sea.period_s: waves of {_num(height)} m under {_num(wind)} m/s of wind are {own:.1f} s apart, not {_num(seconds)}. "
                               "Use from_wind, or say `swell: yes`.")
                    break
                seconds = seconds if period else own
            else:
                height, seconds = raised_by(wind, fetch)
                if height > TABLE["sea.height_m"].high:
                    bad.append(f"sea: {_num(wind)} m/s over {_num(fetch)} km raises {height:.1f} m of waves. Nothing over "
                               f"{_num(TABLE['sea.height_m'].high)} m was ever tested here: less wind or less fetch.")
                    break
            if height and seconds and height > STEEPEST * _length(seconds):
                bad.append(f"sea: waves of {height:.2g} m only {seconds:.2g} s apart are so steep that they break, and ours cannot. "
                           + (f"At this height at least {math.sqrt(2 * math.pi * height / (9.81 * STEEPEST)) + 0.05:.1f} s." if by_hand else "Give more fetch_km."))
                break
    wind, rain, see, clouds = s.wind.speed_ms, s.air.rain_mm_h, s.air.visibility_km, s.sky.clouds_share
    if span(see)[0] < FOG_KM and span(wind)[1] > FOG_WIND:
        bad.append(f"air.visibility_km: fog does not stay in {_num(span(wind)[1])} m/s of wind. At most {_num(FOG_WIND)} m/s, or {_num(FOG_KM)} km and more.")
    if span(rain)[1] > 0 and span(clouds)[0] < 0.5:
        bad.append("sky.clouds_share: rain needs clouds: 0.5 or more.")
    if "off" not in (s.boat.camera, s.spray.detail) and s.spray.detail != s.boat.camera:
        bad.append(f"spray.detail: `{s.spray.detail}` spray does not go with a `{s.boat.camera}` camera. Write {s.boat.camera} here too, or off.")
    return bad


def notes(s: Scenario, camera: bool = True) -> list[str]:
    """What a file asks for that the simulator shows only in part, or that nothing on this boat will show. camera=False: the run leaves it out."""
    out, blind = [], s.boat.camera == "off" or not camera
    if span(s.air.rain_mm_h)[1] > 0:
        out.append("air.rain_mm_h: " + ("this boat has no camera, so nothing will show the rain." if blind else
                                        "the camera shows it. The lidar does not know of it yet."))
    if span(s.air.visibility_km)[0] < TABLE["air.visibility_km"].default:
        out.append("air.visibility_km: " + ("this boat has no camera, so nothing will show the haze." if blind else
                                            "the camera shows it. The lidar does not know of it yet."))
    if blind and s.sky != Sky():
        out.append("sky: this boat has no camera, so nothing will show it.")
    return out


def _about(low: float, high: float) -> str:
    return f"about {low:.2f}" if high - low < 0.005 else f"{low:.2f} to {high:.2f}"


def summary(s: Scenario) -> str:
    """What this world is like, in a sentence or two."""
    from .seastate import code_of

    wind, out = span(s.wind.speed_ms), []
    several = lambda f, digits, unit: (lambda v: f"{min(v):.{digits}f}{'' if max(v) - min(v) < 10**-digits else f' to {max(v):.{digits}f}'} {unit}")(f)
    if wind[1] > 0:
        out.append(f"Wind {several(wind, 1, 'm/s')} ({several([1.944 * w for w in wind], 0, 'knots')}), from {show_value(s.wind.from_deg)} degrees; "
                   f"{several([w * float(profile(torch.tensor(0.535))) for w in wind], 1, 'm/s')} at the boat's side.")
    if s.sea.height_m == "from_wind":
        made = [raised_by(w, f) for w, f in _corners(s.wind.speed_ms, s.sea.fetch_km)]
        heights, periods = [m[0] for m in made], [m[1] for m in made]
    else:
        heights = span(s.sea.height_m)
        periods = span(s.sea.period_s) if s.sea.period_s != "from_wind" else [
            float(period_of(torch.tensor(h), torch.tensor(w))) if h and w else 0.0 for h, w in _corners(s.sea.height_m, s.wind.speed_ms)]
    if max(heights) > 0:
        codes = sorted({int(code_of(h)) for h in heights})
        out.append(f"Waves {several(heights, 2, 'm')} high, {several(periods, 1, 's')} apart: sea state {' to '.join(map(str, dict.fromkeys((codes[0], codes[-1]))))}.")
    else:
        out.append("Flat water." if wind[1] == 0 or s.sea.swell else "")
    if span(s.air.rain_mm_h)[1] > 0:
        out.append(f"Rain {several(span(s.air.rain_mm_h), 0, 'mm/h')}, {several([100 * c for c in span(s.sky.clouds_share)], 0, '%')} of the sky under cloud.")
    if span(s.air.visibility_km)[0] < TABLE["air.visibility_km"].default:
        out.append(f"One can see {show_value(s.air.visibility_km).strip('[]').replace(', ', ' to ')} km.")
    return " ".join(o for o in out if o)


# ---- writing

def show_value(v) -> str:
    """A value as it stands in a file."""
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, tuple):
        return f"[{_num(v[0])}, {_num(v[1])}]"
    return v if isinstance(v, str) else _num(v)


def comment(r: Row) -> str:
    """What a file says beside a setting: at most 90 characters (a test counts them)."""
    return f"{'PLANNED, not simulated yet: ' if r.state == PLANNED else ''}{f'[{r.unit}] ' if r.unit else ''}{r.means}"


def to_yaml(s: Scenario) -> str:
    """The file of a scenario, comments and all."""
    lines = ["# What world this test runs in. One value, or [low, high]: one draw for each world.",
             "# More: docs/SCENARIOS.md. After a change: python tools/scenario.py check FILE",
             "", f"about: {_quoted(s.about)}"]
    for g, title in GROUPS.items():
        lines += ["", f"{g + ':':<26}# {title}"]
        for r in TABLE.values():
            if r.group == g:
                lines.append(f"{f'  {r.key}: {show_value(s.get(r.name))}':<25} # {comment(r)}")
    return "\n".join(lines) + "\n"


def _quoted(text: str) -> str:
    import yaml

    return yaml.safe_dump(text, default_style='"', allow_unicode=True, width=math.inf).strip()


def schema() -> dict:
    """The same table as JSON Schema, for editors and agents."""
    def one(r: Row) -> dict:
        if r.switch:
            kind = {"type": "boolean"}
        else:
            number = {"type": "integer" if isinstance(r.default, int) else "number", "minimum": r.low, "maximum": r.high}
            kinds = ([number] if r.low is not None else []) + ([{"enum": [*r.words, *([False] if "off" in r.words else [])]}] if r.words else [])
            if r.span:
                kinds.append({"type": "array", "items": number, "minItems": 2, "maxItems": 2, "description": "[low, high]: one draw per world"})
            kind = kinds[0] if len(kinds) == 1 else {"anyOf": kinds}
        if r.state == PLANNED:
            kind = {"const": r.default}
        return {**kind, "default": r.default, "description": f"{r.full}{f' Unit: {r.unit}.' if r.unit else ''}{' PLANNED: only the default is accepted.' if r.state == PLANNED else ''}"}
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", "title": "Scenario", "type": "object", "additionalProperties": False,
            "properties": {"about": {"type": "string", "description": "One line: what this scenario is for."},
                           **{g: {"type": ["object", "null"], "description": title, "additionalProperties": False,
                                  "properties": {r.key: one(r) for r in TABLE.values() if r.group == g}} for g, title in GROUPS.items()}}}
