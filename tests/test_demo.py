"""Tests for the playable demo: the JavaScript rules engine and the real page."""
import os
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "offline-demo" / "leduc-coach.html"
sys.path.insert(0, str(ROOT / "src"))

from arena import exact_match_value                      # noqa: E402
from baselines import baseline_policies                  # noqa: E402
from cfr import TabularCFR                               # noqa: E402
from games import Leduc                                  # noqa: E402
from tree import build_tree                              # noqa: E402


@pytest.fixture(scope="module")
def world():
    game = Leduc()
    tree = build_tree(game)
    bots = baseline_policies(tree)
    solver = TabularCFR(tree, "cfr+")
    for _ in range(3000):
        solver.step()
    agents = {"CFR+": solver.average_policy(), "TAG": bots["TAG"],
              "Random": bots["Random"], "AlwaysRaise": bots["Always-Raise"],
              "AlwaysCall": bots["Always-Call"],
              "DeepCFR": np.load(ROOT / "results" / "week3" / "policies" / "deepcfr_s2.npy")}
    return game, tree, agents


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_js_engine_matches_python_exact_values(world):
    """The JS port of the rules + the embedded policies reproduce Python's exact matchup values."""
    _, tree, agents = world
    helper = Path(__file__).with_name("check_engine.cjs")
    out = json.loads(subprocess.check_output(["node", str(helper), str(DEMO)], text=True))
    assert out["_missing"] == 0                           # every reachable infoset has a policy entry
    checked = 0
    for name, value in out.items():
        if name.startswith("_"):
            continue
        a, b = name.split(" vs ")
        assert value == pytest.approx(exact_match_value(tree, agents[a], agents[b]), abs=1e-3), name
        checked += 1
    assert checked == len(agents) * (len(agents) - 1) // 2


def _python_payoff(game, rec):
    s = game.initial_state().child(rec["deal"][0] * 6 + rec["deal"][1])
    for a in rec["actions"]:
        if s.is_chance():
            s = s.child(rec["deal"][2])
        assert not s.is_terminal() and a in s.legal_actions()
        s = s.child(a)
    if s.is_chance():
        s = s.child(rec["deal"][2])
    assert s.is_terminal()
    return s.returns()[rec["seat"]]


def test_page_plays_hands_that_agree_with_the_python_engine(world):
    """Drive the real page with random legal clicks and replay every hand through the Python game."""
    sync_api = pytest.importorskip("playwright.sync_api")
    game, _, _ = world
    fast = "const st=window.setTimeout; window.setTimeout=(f,d)=>st(f,0);"
    errors = []

    def play(page, n, rng):
        recs = []
        while len(recs) < n:
            page.wait_for_function("() => !document.getElementById('next').hidden || "
                                   "['btnFold','btnCall','btnRaise'].some(i => !document.getElementById(i).disabled)")
            if page.is_visible("#next"):
                recs.append(json.loads(page.evaluate(
                    "() => { const h=__bluffnet.hand; return JSON.stringify({deal:h.deal, seat:h.seat, "
                    "actions:h.decisions.map(d=>d.a), payoff:h.payoff}); }")))
                page.click("#next")
            else:
                ids = [i for i in ("btnFold", "btnCall", "btnRaise") if page.is_enabled("#" + i)]
                page.click("#" + rng.choice(ids))
        return recs

    try:
        with sync_api.sync_playwright() as p:
            executable = os.getenv("CHROMIUM_EXECUTABLE")
            browser = p.chromium.launch(executable_path=executable)
            page = browser.new_page()
            page.add_init_script(fast)
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(DEMO.as_uri())
            rng = random.Random(11)
            for opp in ("CFR+", "DeepCFR", "TAG"):
                page.select_option("#opp", opp)
                recs = play(page, 30, rng)
                assert {r["seat"] for r in recs} == {0, 1}
                for r in recs:
                    assert _python_payoff(game, r) == r["payoff"]
                sess = page.evaluate("() => ({total: __bluffnet.session.total, hands: __bluffnet.session.hands})")
                assert sess == {"total": sum(r["payoff"] for r in recs), "hands": 30}
            page.check("#dup")                            # duplicate deals: same cards, seats swapped
            recs = play(page, 20, rng)
            for i in range(0, 20, 2):
                assert recs[i]["deal"] == recs[i + 1]["deal"] and recs[i]["seat"] != recs[i + 1]["seat"]
            assert page.evaluate("() => __bluffnet.session.pairs") == [
                recs[i]["payoff"] + recs[i + 1]["payoff"] for i in range(0, 20, 2)][:10]
            browser.close()
    except sync_api.Error as exc:                         # browser binaries not installed
        pytest.skip(f"Playwright browser unavailable: {exc}")
    assert errors == []
