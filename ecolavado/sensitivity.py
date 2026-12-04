"""Módulo P4 (Parte A): Análisis de sensibilidad mediante muestreo Dirichlet."""

from __future__ import annotations

from collections.abc import Callable
import numpy as np
import pandas as pd

EXPECTED_CRITERIA = ["Z1", "Z2", "Z3", "Z4", "Z5", "Z6"]
EXPECTED_IDS = ["A1", "A2", "A3", "A4", "A5"]

RankerFn = Callable[[pd.DataFrame, pd.Series, pd.Series], pd.DataFrame]


def generate_dirichlet_weights(
    n_scenarios: int = 20,
    criteria: list[str] | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Genera `n_scenarios` vectores globales de pesos positivos que suman 1."""
    cols = criteria if criteria is not None else EXPECTED_CRITERIA
    rng = np.random.default_rng(seed)
    raw_weights = rng.dirichlet(np.ones(len(cols)), size=n_scenarios)

    scenarios = pd.DataFrame(raw_weights, columns=cols)
    scenarios.insert(0, "scenario", np.arange(1, n_scenarios + 1))
    return scenarios


def run_sensitivity(
    p1: pd.DataFrame,
    directions: pd.Series,
    ranker: RankerFn,
    seed: int = 42,
    n_scenarios: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Ejecuta `ranker(p1, weights, directions)` sobre 20 vectores aleatorios de pesos.

    Regla de desempate:
        Si dos o más alternativas empatan en puntaje o posición, se ordenan
        alfabéticamente por `id` ascendente (A1 < A2 < A3 < A4 < A5).
    """
    if list(p1.columns) != EXPECTED_CRITERIA:
        raise ValueError(f"Columnas de p1 inválidas: {list(p1.columns)}")
    if list(directions.index) != EXPECTED_CRITERIA:
        raise ValueError(f"Índices de directions inválidos: {list(directions.index)}")

    scenarios = generate_dirichlet_weights(
        n_scenarios=n_scenarios,
        criteria=EXPECTED_CRITERIA,
        seed=seed,
    )

    ranking_records: list[pd.DataFrame] = []
    win_counts: dict[str, int] = {alt_id: 0 for alt_id in EXPECTED_IDS}

    for _, row in scenarios.iterrows():
        scen_id = int(row["scenario"])
        w_series = pd.Series(
            data=row[EXPECTED_CRITERIA].to_numpy(dtype=float),
            index=pd.Index(EXPECTED_CRITERIA, name="id"),
            name="weight",
        )

        res = ranker(p1, w_series, directions).copy()
        if not {"id", "score", "rank"}.issubset(res.columns):
            raise ValueError("El ranker debe retornar columnas ['id', 'score', 'rank'].")

        res = res.sort_values(by=["rank", "id"], ascending=[True, True]).reset_index(drop=True)
        res["rank"] = np.arange(1, len(res) + 1)
        res.insert(0, "scenario", scen_id)

        winner_id = str(res.loc[0, "id"])
        win_counts[winner_id] = win_counts.get(winner_id, 0) + 1
        ranking_records.append(res[["scenario", "id", "score", "rank"]])

    sensitivity_ranking = pd.concat(ranking_records, ignore_index=True)

    wins = pd.DataFrame(
        {
            "id": EXPECTED_IDS,
            "wins": [win_counts[alt_id] for alt_id in EXPECTED_IDS],
        }
    )
    wins["win_frequency"] = wins["wins"] / float(n_scenarios)
    wins = wins.sort_values(by=["wins", "id"], ascending=[False, True]).reset_index(drop=True)

    return scenarios, sensitivity_ranking, wins