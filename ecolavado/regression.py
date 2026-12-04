"""Módulo P4 (Parte B): Regresión lineal de precios sintéticos y AHP híbrido."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_IDS = ["A1", "A2", "A3", "A4", "A5"]
SCENARIO_DISCOUNTS = {
    "A1": 0.02,
    "A2": 0.10,
    "A3": 0.05,
    "A4": 0.15,
    "A5": 0.04,
}

RankerFn = Callable[[pd.DataFrame, pd.Series, pd.Series], pd.DataFrame]


def generate_prices(
    seed: int = 42,
    alternatives_path: str | Path | None = None,
    n_per_alt: int = 100,
) -> pd.DataFrame:
    """Genera 500 observaciones sintéticas de precios (100 por perfil).

    Ecuación generadora:
        precio = base * [1 + 0.35*(TRM - 4000)/4000 + 0.10*(demanda - 1) - descuento] + N(0, 40000)
    """
    alt_file = Path(alternatives_path) if alternatives_path is not None else PROJECT_ROOT / "data" / "alternatives.csv"
    alternatives = pd.read_csv(alt_file, encoding="utf-8")
    if list(alternatives["id"]) != EXPECTED_IDS:
        raise ValueError(f"IDs esperados {EXPECTED_IDS}, recibidos {list(alternatives['id'])}")

    rng = np.random.default_rng(seed)
    frames: list[pd.DataFrame] = []

    for _, row in alternatives.iterrows():
        alt_id = str(row["id"])
        base_price = float(row["price_cop"])

        trm = rng.uniform(3500.0, 4500.0, size=n_per_alt)
        discount = rng.uniform(0.0, 0.20, size=n_per_alt)
        demand = rng.uniform(0.8, 1.2, size=n_per_alt)
        noise = rng.normal(0.0, 40_000.0, size=n_per_alt)

        multiplier = 1.0 + 0.35 * ((trm - 4000.0) / 4000.0) + 0.10 * (demand - 1.0) - discount
        synthetic_price = np.maximum(base_price * multiplier + noise, 1_000.0)

        frames.append(
            pd.DataFrame(
                {
                    "id": alt_id,
                    "base_price_cop": base_price,
                    "trm": trm,
                    "discount": discount,
                    "demand": demand,
                    "price_cop": synthetic_price,
                }
            )
        )

    return pd.concat(frames, ignore_index=True)


def fit_price_model(
    synthetic_df: pd.DataFrame,
    seed: int = 42,
) -> tuple[Pipeline, pd.DataFrame, pd.DataFrame]:
    """Ajusta regresión lineal (80/20 estratificado) y retorna (pipeline, metrics_df, test_eval_df)."""
    features = ["id", "trm", "discount", "demand"]
    X = synthetic_df[features]
    y = synthetic_df["price_cop"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=seed,
        stratify=synthetic_df["id"],
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("id_ohe", OneHotEncoder(drop="first", sparse_output=False), ["id"]),
            ("num", "passthrough", ["trm", "discount", "demand"]),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    metrics_df = pd.DataFrame(
        [
            {
                "split": "test_20pct",
                "n_train": len(X_train),
                "n_test": len(X_test),
                "mae_cop": float(mean_absolute_error(y_test, y_pred)),
                "rmse_cop": float(root_mean_squared_error(y_test, y_pred)),
                "r2": float(r2_score(y_test, y_pred)),
            }
        ]
    )

    test_eval_df = X_test.copy()
    test_eval_df["observed_price_cop"] = y_test.to_numpy()
    test_eval_df["predicted_price_cop"] = y_pred
    test_eval_df = test_eval_df.reset_index(drop=True)

    return model, metrics_df, test_eval_df


def predict_scenario_prices(
    model: Pipeline,
    p1: pd.DataFrame,
    trm: float = 4200.0,
    demand: float = 1.1,
    discounts: dict[str, float] | None = None,
    max_budget_cop: float = 2_800_000.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Predice precios para el escenario común y construye `p1_predicted` reemplazando solo Z1."""
    disc_map = discounts if discounts is not None else SCENARIO_DISCOUNTS

    scenario_inputs = pd.DataFrame(
        {
            "id": EXPECTED_IDS,
            "trm": [float(trm)] * len(EXPECTED_IDS),
            "discount": [float(disc_map[alt_id]) for alt_id in EXPECTED_IDS],
            "demand": [float(demand)] * len(EXPECTED_IDS),
        }
    )

    pred_prices = model.predict(scenario_inputs)
    if (pred_prices <= 0).any():
        raise ValueError("El modelo predijo precios no positivos.")

    predictions_df = scenario_inputs.copy()
    predictions_df["base_price_cop"] = [float(p1.loc[alt_id, "Z1"]) for alt_id in EXPECTED_IDS]
    predictions_df["predicted_price_cop"] = pred_prices
    predictions_df["delta_cop"] = predictions_df["predicted_price_cop"] - predictions_df["base_price_cop"]
    predictions_df["delta_pct"] = (predictions_df["delta_cop"] / predictions_df["base_price_cop"]) * 100.0
    predictions_df["within_budget"] = predictions_df["predicted_price_cop"] <= max_budget_cop

    p1_predicted = p1.copy()
    p1_predicted["Z1"] = predictions_df.set_index("id")["predicted_price_cop"]

    return predictions_df, p1_predicted


def run_hybrid_ahp(
    p1: pd.DataFrame,
    p1_predicted: pd.DataFrame,
    weights: pd.Series,
    directions: pd.Series,
    ranker: RankerFn,
    max_budget_cop: float = 2_800_000.0,
) -> pd.DataFrame:
    """Repite AHP con Z1 predicho y pesos originales, comparando contra el ranking base."""
    if not np.allclose(
        p1[["Z2", "Z3", "Z4", "Z5", "Z6"]].to_numpy(),
        p1_predicted[["Z2", "Z3", "Z4", "Z5", "Z6"]].to_numpy(),
    ):
        raise ValueError("Solo la columna Z1 debe modificarse en p1_predicted.")

    base_rank = ranker(p1, weights, directions).rename(
        columns={"score": "base_score", "rank": "base_rank"}
    )
    hybrid_rank = ranker(p1_predicted, weights, directions).rename(
        columns={"score": "hybrid_score", "rank": "hybrid_rank"}
    )

    comparison = base_rank.merge(hybrid_rank, on="id", how="inner")
    comparison["base_price_cop"] = [float(p1.loc[alt_id, "Z1"]) for alt_id in comparison["id"]]
    comparison["predicted_price_cop"] = [float(p1_predicted.loc[alt_id, "Z1"]) for alt_id in comparison["id"]]
    comparison["feasible_budget"] = comparison["predicted_price_cop"] <= max_budget_cop
    comparison["rank_change"] = comparison["base_rank"] - comparison["hybrid_rank"]
    return comparison.sort_values(by=["hybrid_rank", "id"]).reset_index(drop=True)


def fit_predict(
    seed: int = 42,
    alternatives_path: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Contrato compacto: genera datos, entrena modelo y predice precios del escenario común."""
    alt_file = Path(alternatives_path) if alternatives_path is not None else PROJECT_ROOT / "data" / "alternatives.csv"
    alternatives = pd.read_csv(alt_file, encoding="utf-8").set_index("id")
    p1_ref = pd.DataFrame(index=alternatives.index)
    p1_ref["Z1"] = alternatives["price_cop"]

    synthetic_df = generate_prices(seed=seed, alternatives_path=alt_file, n_per_alt=100)
    model, metrics_df, _ = fit_price_model(synthetic_df, seed=seed)
    predictions_df, _ = predict_scenario_prices(model, p1_ref)
    return synthetic_df, metrics_df, predictions_df


def _provisional_ahp_ranker(p1: pd.DataFrame, weights: pd.Series, directions: pd.Series) -> pd.DataFrame:
    """Ranker de respaldo solo mientras P2 termina de integrar ecolavado/ahp.py."""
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


def run_p4_pipeline(seed: int = 42) -> None:
    """Genera todos los archivos CSV y figuras de P4 en outputs/p4/."""
    from ecolavado.data import load_inputs
    from ecolavado.sensitivity import run_sensitivity

    out_dir = PROJECT_ROOT / "outputs" / "p4"
    out_dir.mkdir(parents=True, exist_ok=True)

    p1, directions = load_inputs(PROJECT_ROOT / "data")

    # Intentar cargar rank_ahp y pesos oficiales de P2; si no están, usar respaldo provisional
    weights_file = PROJECT_ROOT / "outputs" / "p2" / "weights.csv"
    try:
        from ecolavado.ahp import rank_ahp
        if not weights_file.exists():
            raise FileNotFoundError("Aún no existe outputs/p2/weights.csv")
        weights = pd.read_csv(weights_file).set_index("id")["weight"]
        # Verificar que rank_ahp ya esté implementado
        _ = rank_ahp(p1, weights, directions)
        active_ranker = rank_ahp
        source_tag = "Oficial P2"
    except (NotImplementedError, FileNotFoundError, ImportError, AttributeError):
        print("[AVISO] P2 aún no está integrado en develop; usando pesos y ranker provisionales.")
        weights = pd.Series([0.25, 0.10, 0.15, 0.10, 0.20, 0.20], index=p1.columns, name="weight")
        active_ranker = _provisional_ahp_ranker
        source_tag = "Provisional (esperando P2)"

    # 1. Sensibilidad (20 escenarios Dirichlet)
    scenarios, sensitivity_ranking, wins = run_sensitivity(p1, directions, active_ranker, seed=seed, n_scenarios=20)
    scenarios.to_csv(out_dir / "scenarios.csv", index=False)
    sensitivity_ranking.to_csv(out_dir / "sensitivity_ranking.csv", index=False)
    wins.to_csv(out_dir / "wins.csv", index=False)

    wins_ordered = wins.set_index("id").loc[EXPECTED_IDS].reset_index()
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=200)
    bars = ax.bar(wins_ordered["id"], wins_ordered["win_frequency"] * 100.0, color="#4F46E5", alpha=0.9)
    for bar, w_cnt in zip(bars, wins_ordered["wins"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.5,
            f"{bar.get_height():.0f}% ({w_cnt}/20)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_ylim(0, max(wins_ordered["win_frequency"] * 100.0) + 15)
    ax.set_title(f"Sensibilidad AHP: Frecuencia de Victorias [{source_tag}]")
    ax.set_xlabel("Alternativa")
    ax.set_ylabel("Frecuencia de primer lugar (%)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig.savefig(out_dir / "sensitivity_wins.png", dpi=200)
    plt.close(fig)

    # 2. Regresión de precios sintéticos
    synthetic_df = generate_prices(seed=seed, n_per_alt=100)
    synthetic_df.to_csv(out_dir / "synthetic_prices.csv", index=False)

    model, metrics_df, test_eval_df = fit_price_model(synthetic_df, seed=seed)
    metrics_df.to_csv(out_dir / "regression_metrics.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=200)
    for alt_id, group in test_eval_df.groupby("id"):
        ax.scatter(
            group["observed_price_cop"] / 1e6,
            group["predicted_price_cop"] / 1e6,
            label=alt_id,
            alpha=0.85,
            s=36,
        )
    lims = [
        min(test_eval_df["observed_price_cop"].min(), test_eval_df["predicted_price_cop"].min()) / 1e6 - 0.1,
        max(test_eval_df["observed_price_cop"].max(), test_eval_df["predicted_price_cop"].max()) / 1e6 + 0.1,
    ]
    ax.plot(lims, lims, "k--", lw=1.2, label="Identidad (y = x)")
    ax.set_title(
        f"Precios Sintéticos: Observados vs. Predichos (R²={metrics_df.loc[0, 'r2']:.4f}, RMSE=${metrics_df.loc[0, 'rmse_cop']:,.0f})"
    )
    ax.set_xlabel("Precio Observado Sintético (Millones COP)")
    ax.set_ylabel("Precio Predicho por Regresión (Millones COP)")
    ax.legend(title="Perfil")
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig.savefig(out_dir / "regression_obs_vs_pred.png", dpi=200)
    plt.close(fig)

    # 3. Escenario común y AHP híbrido
    predictions_df, p1_predicted = predict_scenario_prices(model, p1)
    predictions_df.to_csv(out_dir / "predictions.csv", index=False)
    p1_predicted.to_csv(out_dir / "p1_predicted.csv", index=True)

    hybrid_df = run_hybrid_ahp(p1, p1_predicted, weights, directions, active_ranker)
    hybrid_df.to_csv(out_dir / "hybrid_ranking.csv", index=False)

    comp_ordered = hybrid_df.set_index("id").loc[EXPECTED_IDS].reset_index()
    x = np.arange(len(comp_ordered))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=200)
    ax.bar(x - width / 2, comp_ordered["base_score"], width, label="AHP Base (Z1 original)", color="#0F766E")
    ax.bar(x + width / 2, comp_ordered["hybrid_score"], width, label="AHP Híbrido (Z1 predicho)", color="#D97706")
    ax.set_xticks(x)
    ax.set_xticklabels(comp_ordered["id"])
    ax.set_ylabel("Puntaje Global AHP")
    ax.set_title(f"AHP Base vs. AHP Híbrido [{source_tag}]")
    ax.legend()
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig.savefig(out_dir / "hybrid_comparison.png", dpi=200)
    plt.close(fig)

    print(f"Archivos de P4 generados correctamente en {out_dir} ({source_tag}).")


if __name__ == "__main__":
    run_p4_pipeline(seed=42)