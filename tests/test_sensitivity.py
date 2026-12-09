"""Pruebas unitarias para el módulo P4 de sensibilidad (ecolavado.sensitivity)."""

import numpy as np
import pandas as pd

from ecolavado.data import ROOT, load_inputs
from ecolavado.sensitivity import run_sensitivity


def dummy_ranker(p1: pd.DataFrame, weights: pd.Series, directions: pd.Series) -> pd.DataFrame:
    """Ranker lineal simple para probar sensibilidad de forma aislada."""
    norm = pd.DataFrame(index=p1.index)
    for col in p1.columns:
        if directions[col] == "max":
            norm[col] = p1[col] / p1[col].sum()
        else:
            inv = 1.0 / p1[col]
            norm[col] = inv / inv.sum()

    scores = norm.dot(weights)
    out = pd.DataFrame({"id": scores.index, "score": scores.to_numpy()})
    out = out.sort_values(by=["score", "id"], ascending=[False, True]).reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1)
    return out


def test_sensitivity_reproducibility_and_counts():
    p1, directions = load_inputs(ROOT / "data")

    scen1, rank1, wins1 = run_sensitivity(p1, directions, dummy_ranker, seed=42)
    scen2, rank2, wins2 = run_sensitivity(p1, directions, dummy_ranker, seed=42)

    pd.testing.assert_frame_equal(scen1, scen2)
    pd.testing.assert_frame_equal(rank1, rank2)
    pd.testing.assert_frame_equal(wins1, wins2)

    assert scen1.shape == (20, 7)
    weight_sums = scen1[["Z1", "Z2", "Z3", "Z4", "Z5", "Z6"]].sum(axis=1)
    np.testing.assert_allclose(weight_sums.to_numpy(), np.ones(20), rtol=0, atol=1e-12)
    assert (scen1[["Z1", "Z2", "Z3", "Z4", "Z5", "Z6"]] > 0).all().all()

    assert rank1.shape == (100, 4)
    assert wins1.shape == (5, 3)
    assert int(wins1["wins"].sum()) == 20
    np.testing.assert_allclose(wins1["win_frequency"].sum(), 1.0, rtol=0, atol=1e-12)