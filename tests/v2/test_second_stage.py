"""The second stage: it reads the recent output of a first model and confirms or rejects."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from acras_v2.models import second_stage as ss


def first_stage(p, t0=0, station="ACRAS1-8"):
    p = np.asarray(p, dtype=np.float32)
    return pd.DataFrame({"station": station, "t": t0 + np.arange(len(p)), "probability": p})


def test_the_history_only_reads_the_past():
    rng = np.random.default_rng(0)
    p = rng.random(600)
    a = ss.history([first_stage(p)])
    q = p.copy()
    q[400:] = rng.random(200)
    b = ss.history([first_stage(q)])
    cols = [c for c in a if c not in ("station", "t")]
    assert np.allclose(a[cols][:400], b[cols][:400]) and not np.allclose(a[cols][400:], b[cols][400:])


def test_the_history_starts_again_after_a_break_and_at_another_station():
    loud = first_stage(np.full(100, 0.99))
    after = first_stage(np.full(50, 0.01), t0=500)
    other = first_stage(np.full(50, 0.01), station="ACRAS2-8")
    h = ss.history([pd.concat([loud, after, other], ignore_index=True)])
    low = h[(h["t"] >= 500) | (h["station"] == "ACRAS2-8")]
    assert np.allclose(low["run0_max_120"], low["run0_now"]) and len(low) == 100


def test_known_values():
    p = np.full(130, 0.5)
    p[100:110] = 1 / (1 + np.exp(-4))  # log-odds 4 for 10 s
    h = ss.history([first_stage(p)]).set_index("t")
    assert np.isclose(h.loc[109, "run0_now"], 4, atol=1e-4) and np.isclose(h.loc[109, "run0_mean_30"], 4 / 3, atol=1e-4)
    assert np.isclose(h.loc[125, "run0_max_30"], 4, atol=1e-4) and h.loc[125, "run0_above_60"] == 10


@pytest.mark.parametrize("kind", ["trees", "weighted_sum"])
def test_a_fold_is_judged_by_a_second_stage_that_never_saw_its_labels(kind):
    """Fold 2 has a trap: there, what the first stage finds sure is always wrong. The second stage must not know."""
    rng = np.random.default_rng(0)
    tables = []
    for k in range(5):
        p = np.where(np.arange(4000) // 100 % 10 == 0, 0.9, 0.1) + rng.normal(0, 0.02, 4000)
        d = first_stage(np.clip(p, 0.01, 0.99), t0=100_000 * k)
        label = (p > 0.5).astype(int) if k != 2 else (p < 0.5).astype(int)
        tables.append(ss.history([d]).merge(d[["station", "t"]].assign(label=label)))
    out = ss.judge(tables, 0, kind)
    for k, d in enumerate(out):
        p, sure = d["probability"].to_numpy(), tables[k]["run0_now"].to_numpy() > 0
        assert p[sure].mean() > 0.6 and p[~sure].mean() < 0.4, k  # the trap is a quarter of the other folds' training
