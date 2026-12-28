"""Scenario files (usv_core/scenario.py, tools/scenario.py): what they accept, what they refuse and with which words, and that file comments,
guide and schema say what the table says.

    PYTHONPATH=usv_core python3 -m pytest usv_core/tests/test_scenario.py -q
"""

import dataclasses
import importlib.util
import json
import re
from pathlib import Path

import pytest

from usv_core import scenario as sc

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("scenario_tool", ROOT / "tools" / "scenario.py")
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)


def problems(text):
    with pytest.raises(sc.ScenarioError) as e:
        sc.parse(text)
    return e.value.problems


# ---- the file and the object

def test_yaml_in_and_out_gives_the_same_object():
    for s in [sc.Scenario(), *(sc.load(n) for n in sc.names()),
              sc.parse('about: \'a "quoted": word, yes\'\nwind: {speed_ms: [3.25, 7], from_deg: -90}\nboat: {camera: off, lidar: no}\nrun: {seed: 7}')]:
        assert sc.parse(sc.to_yaml(s)) == s


def test_a_scenario_cannot_be_changed_after_loading():
    s = sc.load("calm")
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.wind.speed_ms = 5
    hash(s)


def test_left_out_means_the_default_of_the_table():
    s = sc.parse("wind: {speed_ms: 8}")
    for r in sc.TABLE.values():
        assert s.get(r.name) == (8.0 if r.name == "wind.speed_ms" else r.default), r.name
    assert sc.parse("") == sc.parse("wind:\nsea:") == sc.Scenario()


def test_a_pair_is_a_range_and_an_equal_pair_one_value():
    s = sc.parse("wind: {speed_ms: [3, 9], gust_share: [0.1, 0.1]}")
    assert s.wind.speed_ms == (3.0, 9.0) and s.wind.gust_share == 0.1


# ---- what everyone reads comes from the table

def test_ready_made_files_carry_the_comments_of_the_table():
    for n in sc.names():
        text = (sc.FOLDER / f"{n}.yaml").read_text()
        assert text == sc.to_yaml(sc.load(n)), f"{n}: run python tools/scenario.py refresh"
        assert all(len(c) <= 90 for c in re.findall(r"# (.*)", text)), n
        assert sc.load(n).about, n


def test_the_guide_is_in_step_with_the_table():
    text = tool.GUIDE.read_text()
    assert tool.guide(text) == text, "run python tools/scenario.py refresh"
    for r in sc.TABLE.values():
        assert f"| `{r.key}` |" in text and r.full in text


def test_the_schema_takes_every_ready_made_file_and_no_planned_setting():
    schema = json.loads(json.dumps(sc.schema()))
    for r in sc.TABLE.values():
        entry = schema["properties"][r.group]["properties"][r.key]
        assert entry["default"] == r.default and (entry.get("const") == r.default) == (r.state == sc.PLANNED)
    check = pytest.importorskip("jsonschema")
    import yaml
    for n in sc.names():
        check.validate(yaml.safe_load((sc.FOLDER / f"{n}.yaml").read_text()), schema)
    for wrong in ({"wind": {"speed_ms": 99}}, {"wind": {"sped_ms": 9}}, {"air": {"rain_mm_h": 5}}, {"boat": {"camera": "big"}}):
        with pytest.raises(check.ValidationError):
            check.validate(wrong, schema)


def test_settings_that_work_are_read_by_some_code_and_planned_ones_by_none():
    code = "\n".join(p.read_text() for d in ("usv_core/usv_core", "usv_lab/usv_lab") for p in (ROOT / d).rglob("*.py") if p.name != "scenario.py")
    code += (ROOT / "usv_core/usv_core/scenario.py").read_text().split("def usv_bow")[1].split("def names")[0]
    for r in sc.TABLE.values():
        read = re.search(rf"\.{r.key}\b", code) is not None
        assert read == (r.state == sc.WORKS), f"{r.name} is {r.state}, read by code: {read}"


# ---- what is refused

PLANNED = {"air.rain_mm_h": "5", "air.visibility_km": "3", "sky.clouds_share": "0.8", "sky.sun_height_deg": "60", "sky.sun_from_deg": "90",
           "run.weather_changes": "yes"}


def test_planned_settings_are_refused_with_a_sentence_that_says_so():
    assert set(PLANNED) == {r.name for r in sc.TABLE.values() if r.state == sc.PLANNED}
    for name, value in PLANNED.items():
        group, key = name.split(".")
        said = [p for p in problems(f"{group}: {{{key}: {value}}}") if p.startswith(name) and "PLANNED, not simulated yet" in p]
        assert len(said) == 1, name
        sc.parse(f"{group}: {{{key}: {sc.show_value(sc.TABLE[name].default)}}}")                # its default is fine


@pytest.mark.parametrize("text, says", [
    ("wnd: {speed_ms: 3}", ["wnd: no such group", "Did you mean wind?"]),
    ("wind: {sped_ms: 3}", ["wind.sped_ms", "Did you mean speed_ms?"]),
    ("wind: {speed_ms: 40}", ["wind.speed_ms: 40 is outside 0 to 35 m/s", "nearest is 35"]),
    ("wind: {speed_ms: 12 m/s}", ["'12 m/s' is not a number alone", "Write 12"]),
    ("wind: {speed_ms: yes}", ["wind.speed_ms", "True"]),
    ("wind: {speed_ms: .nan}", ["wind.speed_ms", "nan"]),
    ("wind: {speed_ms: [9, 3]}", ["the low end comes first: [3, 9]"]),
    ("wind: {speed_ms: [1, 2, 3]}", ["[low, high], not 3 values"]),
    ("wind: 12", ["wind: settings go under it"]),
    ("12", ["not a list of settings"]),
    ("run: {seed: [1, 2]}", ["run.seed: takes one value"]),
    ("run: {seed: 1.5}", ["not a whole number"]),
    ("boat: {camera: vidoe}", ["Did you mean video?"]),
    ("boat: {lidar: 1}", ["neither yes nor no"]),
    ("sea: {height_m: from_wnd}", ["Did you mean from_wind?"]),
    ("wind:\n  speed_ms: 5\n  speed_ms: 6", ["speed_ms stands there twice"]),
    ("wind:\n speed_ms: 5\n   from_deg: 3", ["line 3"]),
    # cannot be true together
    ("wind: {speed_ms: 5}\nsea: {height_m: 3}", ["3 m does not fit 5 m/s of wind over 20 km", "about 0.36 m", "swell: yes"]),
    ("wind: {speed_ms: [5, 12]}\nsea: {height_m: 0.8}", ["0.8 m does not fit 5 m/s"]),
    ("wind: {speed_ms: 12}\nsea: {height_m: 0}", ["flat water under 12 m/s"]),
    ("sea: {height_m: 1}", ["need a wind"]),
    ("wind: {speed_ms: 12}\nsea: {period_s: 5}", ["a period set by hand needs a height_m"]),
    ("wind: {speed_ms: 12}\nsea: {height_m: 0.9, period_s: 9}", ["are 3.9 s apart, not 9"]),
    ("sea: {swell: yes}", ["give height_m and period_s"]),
    ("sea: {swell: yes, height_m: 1}", ["swell can have any period"]),
    ("sea: {swell: yes, height_m: 3, period_s: 4}", ["so steep that they break"]),
    ("wind: {speed_ms: 25}\nsea: {fetch_km: 2}", ["so steep that they break", "more fetch_km"]),
    ("wind: {speed_ms: 25}\nsea: {fetch_km: 300}", ["Nothing over 6 m was ever tested"]),
    ("wind: {speed_ms: 15}\nair: {visibility_km: 0.3}", ["fog does not stay in 15 m/s"]),
    ("air: {rain_mm_h: 5}", ["rain needs clouds"]),
    ("air: {rain_mm_h: 30, visibility_km: 40}\nsky: {clouds_share: 1}", ["through heavy rain"]),
])
def test_what_is_wrong_is_said_with_the_place_and_the_way_out(text, says):
    said = "\n".join(problems(text))
    for s in says:
        assert s in said, said


@pytest.mark.parametrize("text", [
    "wind: {speed_ms: 12}\nsea: {height_m: 1.2}",                                              # within the factor
    "wind: {speed_ms: 12}\nsea: {height_m: 0.9, period_s: 4}",
    "wind: {speed_ms: 5}\nsea: {height_m: 3, period_s: 10, swell: yes}",
    "wind: {speed_ms: 12}\nsea: {height_m: 0, swell: yes}",                                    # wind over flat water, and meant so
    "wind: {speed_ms: 27}\nsea: {fetch_km: [20, 50]}",                                         # a storm, sea state 5
    "wind: {speed_ms: 35}",
])
def test_what_fits_together_is_taken(text):
    sc.parse(text)


def test_all_problems_come_at_once():
    assert len(problems("wind: {speed_ms: 40, gust_shar: 0.1}\nwinds: {}\nsea: {height_m: 3 m}")) == 4


# ---- the tool

def test_the_tool_says_fine_or_what_is_wrong_and_ends_with_0_or_1(tmp_path, capsys):
    good, wrong = tmp_path / "good.yaml", tmp_path / "wrong.yaml"
    good.write_text("wind: {speed_ms: 12}")
    wrong.write_text("wind: {speed_ms: 99}")
    assert tool.main(["check", str(good)]) == 0 and "sea state 3" in capsys.readouterr().out
    assert tool.main(["check", str(wrong)]) == 1 and "nearest is 35" in capsys.readouterr().out
    assert tool.main(["check", str(tmp_path / "none.yaml")]) == 1 and tool.main(["show", "costal_breeze"]) == 1
    assert "coastal_breeze" in capsys.readouterr().out
    for args in (["list"], ["show", "coastal_breeze"], ["explain", "gust_share"], ["explain", "fog"], ["schema"]):
        assert tool.main(args) == 0 and capsys.readouterr().out
    assert tool.main(["explain", "zzz"]) == 1 and tool.main(["check"]) == 1
