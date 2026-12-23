"""Checks that the browser lab, the Python solver and the published tables agree.

    uv run --with numpy --with scipy --with pytest pytest tests

Needs Node on the PATH. Takes about a minute on 4 cores.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import buffet_hopf_solver as solver  # noqa: E402

ENGINE = str(ROOT / "tests" / "lab_engine.js")
N_GRIDS = len(solver.RATIOS) + 1
UNIFORM = solver.RATIOS.index(1.0)
TWICE_AT_TRAILING_EDGE = solver.RATIOS.index(2.0)


def start(*cmd):
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)


def finish(proc):
    out, _ = proc.communicate(timeout=600)
    assert proc.returncode == 0, f"{proc.args} failed"
    return out


@pytest.fixture(scope="session")
def slow_jobs():
    """Start the two slow jobs together so they share the wait."""
    jobs = {
        "script": [start(sys.executable, str(ROOT / "src" / "buffet_hopf_solver.py"))],
        "verdicts": [start("node", ENGINE, "verdicts", *map(str, range(k, N_GRIDS, 3))) for k in range(3)],
    }
    yield jobs
    for proc in jobs["script"] + jobs["verdicts"]:
        if proc.poll() is None:
            proc.kill()


@pytest.fixture(scope="session")
def page_tables():
    return json.loads(finish(start("node", ENGINE, "tables")))


@pytest.fixture(scope="session")
def page_states():
    return json.loads(finish(start("node", ENGINE, "states")))


@pytest.fixture(scope="session")
def script_output(slow_jobs):
    lines = finish(slow_jobs["script"][0]).splitlines()
    return {name: json.loads(value) for name, value in (line.split(" = ", 1) for line in lines)}


@pytest.fixture(scope="session")
def verdicts(slow_jobs):
    runs = [run for proc in slow_jobs["verdicts"] for run in json.loads(finish(proc))]
    return {(run["grid"], run["alpha"]): run for run in runs}


def models(state):
    return tuple(solver.make_model(n, state["mode"], state["ratio"]) for n in (64, 32))


def python_cycle(W, alpha, fine, coarse):
    return solver.fas_mg_cycle(W, alpha, fine, coarse, solver.local_dt(W, fine, cfl=1.6))


def test_browser_and_python_solvers_agree(page_states):
    assert len(page_states) == N_GRIDS
    for state in page_states:
        fine, coarse = models(state)
        W = np.array(state["W"])
        np.testing.assert_allclose(solver.compute_residual(W, 4.9, fine), state["residual"], rtol=0, atol=1e-10)
        np.testing.assert_allclose(python_cycle(W, 4.9, fine, coarse), state["cycle"], rtol=0, atol=1e-10)


def test_multigrid_leaves_the_steady_state_unchanged(page_states):
    for state in page_states:
        fine, coarse = models(state)
        W = np.array(state["steady"])
        assert np.abs(solver.compute_residual(W, 3.4, fine)).max() < 1e-9
        np.testing.assert_allclose(python_cycle(W, 3.4, fine, coarse), W, rtol=0, atol=1e-10)


def test_page_tables_match_the_script(page_tables, script_output):
    # Tolerances allow for last-digit rounding on a different CPU or BLAS.
    fresh = script_output["EIG_DATA"]
    assert page_tables["alphas"] == fresh["alphas"]
    assert len(page_tables["grids"]) == len(fresh["grids"]) == N_GRIDS
    for page, new in zip(page_tables["grids"], fresh["grids"]):
        assert (page["mode"], page["ratio"]) == (new["mode"], new["ratio"])
        for key, tol in (("dt_all", 0.11), ("dt_core", 0.011), ("re_true", 2e-4), ("re_lts", 2e-4)):
            np.testing.assert_allclose(page[key], new[key], rtol=0, atol=tol, err_msg=key)
        for key in ("onset_true", "onset_lts", "onset_cycle"):
            if page[key] is None or new[key] is None:
                assert page[key] is new[key], key
            else:
                assert page[key] == pytest.approx(new[key], abs=5e-3), key


def test_live_verdicts_match_predicted_onset(page_tables, verdicts):
    wrong = []
    for (grid, alpha), run in verdicts.items():
        onset = page_tables["grids"][grid]["onset_cycle"]
        if onset is not None and abs(alpha - onset) < 0.1:
            continue  # growth or decay this close to onset is too slow to judge in one run
        expect_buffet = onset is not None and alpha > onset
        if (run["singh"] == "OSCILLATING") != expect_buffet:
            wrong.append((grid, alpha, onset, run["singh"]))
    assert len(verdicts) == 8 * N_GRIDS
    assert not wrong


def test_outcomes_quoted_on_the_page(verdicts, script_output):
    at_5 = verdicts[UNIFORM, 5]
    assert (at_5["singh"], at_5["decoupled"], at_5["coupled"]) == ("OSCILLATING", "DIVERGED", "CONVERGED")
    # "With cells twice as large at the trailing edge, your scheme settles to a steady flow at 5.0 deg"
    assert verdicts[TWICE_AT_TRAILING_EDGE, 5]["singh"] == "CONVERGED"
    # "At 5.0 deg that already happens near CFL 3-4"
    growth = script_output["IMPLICIT_GROWTH"]["5.0"]
    assert growth["2.0"] > 0 > growth["4.0"]
