import shutil

import numpy as np
import pandas as pd
import pytest

from ecolavado.compromise import (METRICS, PROVISIONAL_WEIGHTS, comparison_table, all_rankings,
                                  deviations, ideal_antiideal, rank_compromise, run_p3)
from ecolavado.data import ROOT, load_inputs


@pytest.fixture
def inputs():
    p1, directions = load_inputs(ROOT / "data")
    return p1, PROVISIONAL_WEIGHTS.copy(), directions


def test_ideal_antiideal(inputs):
    p1, _, d = inputs
    ref = ideal_antiideal(p1, d)
    assert ref.loc["Z1", ["ideal", "antiideal"]].tolist() == [1250000, 2650000]
    assert ref.loc["Z2", ["ideal", "antiideal"]].tolist() == [36, 12]


def test_deviations_range(inputs):
    p1, _, d = inputs
    dev = deviations(p1, d)
    assert ((dev >= 0) & (dev <= 1)).all().all()
    assert (dev.min() == 0).all() and (dev.max() == 1).all()
    assert dev.loc["A1", "Z1"] == 0 and dev.loc["A4", "Z1"] == 1


def test_manual_values(inputs):
    p1, w, d = inputs
    # A4: peor precio; garantía, ruido, agua y emisiones ideales; capacidad (15-11)/(15-9)
    terms = np.array([0.25, 0, 0.15 * 4 / 6, 0, 0, 0])
    expected = {1: terms.sum(), 2: np.sqrt((terms ** 2).sum()), "inf": terms.max()}
    for metric, value in expected.items():
        score = rank_compromise(p1, w, d, metric).set_index("id").loc["A4", "score"]
        assert score == pytest.approx(value)


def test_metric_order_and_ranking(inputs):
    p1, w, d = inputs
    scores = {}
    for m in METRICS:
        r = rank_compromise(p1, w, d, m)
        assert list(r.columns) == ["id", "score", "rank"]
        assert r.score.is_monotonic_increasing and (r.score >= 0).all()
        assert r["rank"].tolist() == [1, 2, 3, 4, 5]
        scores[m] = r.set_index("id").score.sort_index()
    assert (scores["inf"] <= scores[2] + 1e-12).all()
    assert (scores[2] <= scores[1] + 1e-12).all()


def test_aligns_by_label(inputs):
    p1, w, d = inputs
    for m in METRICS:
        pd.testing.assert_frame_equal(rank_compromise(p1, w, d, m),
                                      rank_compromise(p1.iloc[::-1, ::-1], w.iloc[::-1], d, m))


def test_constant_criterion(inputs):
    p1, w, d = inputs
    p1["Z2"] = 24
    assert (deviations(p1, d).Z2 == 0).all()
    assert np.isfinite(rank_compromise(p1, w, d, 2).score).all()


def test_ties_by_id(inputs):
    p1, w, d = inputs
    p1.loc[:, :] = p1.loc["A1"].to_numpy()
    r = rank_compromise(p1.iloc[::-1], w, d, 1)
    assert r.id.tolist() == ["A1", "A2", "A3", "A4", "A5"]


@pytest.mark.parametrize("bad", [
    lambda w: w * 2, lambda w: w.drop("Z1"), lambda w: w.where(w.index != "Z1", np.nan),
    lambda w: pd.Series([-0.1, 0.45, 0.15, 0.1, 0.2, 0.2], index=w.index),
])
def test_invalid_weights(inputs, bad):
    p1, w, d = inputs
    with pytest.raises(ValueError):
        rank_compromise(p1, bad(w), d, 1)


def test_invalid_metric(inputs):
    p1, w, d = inputs
    with pytest.raises(ValueError):
        rank_compromise(p1, w, d, 3)


def test_comparison_with_ahp(inputs):
    p1, w, d = inputs
    fake = pd.DataFrame({"id": p1.index, "score": [0.2] * 5, "rank": [1, 2, 3, 4, 5]})
    table = comparison_table(all_rankings(p1, w, d), fake)
    assert (table.AHP_minus_L1 == table.rank_AHP - table.rank_L1).all()


def test_run_without_p2_is_provisional(tmp_path):
    shutil.copytree(ROOT / "data", tmp_path / "data")
    result = run_p3(tmp_path)
    assert result["provisional"] and result["output_dir"].name == "provisional"
    assert (result["output_dir"] / "compromise_ranking.csv").exists()
