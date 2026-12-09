"""Pruebas unitarias para el módulo P4 de regresión e híbrido (ecolavado.regression)."""

import numpy as np
import pandas as pd

from ecolavado.data import ROOT, load_inputs
from ecolavado.regression import (
    fit_predict,
    fit_price_model,
    generate_prices,
    predict_scenario_prices,
    run_hybrid_ahp,
)
from tests.test_sensitivity import dummy_ranker


def test_synthetic_prices_shape_and_positivity():
    df1 = generate_prices(seed=42)
    df2 = generate_prices(seed=42)

    pd.testing.assert_frame_equal(df1, df2)
    assert df1.shape == (500, 6)
    assert (df1["id"].value_counts() == 100).all()
    assert (df1["price_cop"] > 0).all()


def test_hybrid_replaces_only_z1_and_keeps_weights():
    p1, directions = load_inputs(ROOT / "data")
    synth, metrics_df, preds = fit_predict(seed=42)

    assert len(synth) == 500
    assert metrics_df.loc[0, "n_train"] == 400
    assert metrics_df.loc[0, "n_test"] == 100
    assert metrics_df.loc[0, "r2"] > 0.90
    assert preds["within_budget"].all()

    model, _, _ = fit_price_model(synth, seed=42)
    _, p1_pred = predict_scenario_prices(model, p1)

    assert not np.allclose(p1["Z1"].to_numpy(), p1_pred["Z1"].to_numpy())
    np.testing.assert_allclose(
        p1[["Z2", "Z3", "Z4", "Z5", "Z6"]].to_numpy(),
        p1_pred[["Z2", "Z3", "Z4", "Z5", "Z6"]].to_numpy(),
        rtol=0,
        atol=1e-12,
    )

    weights = pd.Series([0.25, 0.10, 0.15, 0.10, 0.20, 0.20], index=p1.columns)
    weights_before = weights.copy()

    hybrid_df = run_hybrid_ahp(p1, p1_pred, weights, directions, dummy_ranker)
    pd.testing.assert_series_equal(weights, weights_before)
    assert hybrid_df.shape[0] == 5
    assert hybrid_df["feasible_budget"].all()