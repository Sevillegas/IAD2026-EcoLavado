"""P3: programación de compromiso (L1, L2, L∞) y comparación con AHP."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ecolavado.data import CRITERIA, ROOT, load_inputs

METRICS = (1, 2, "inf")
LABELS = {1: "L1", 2: "L2", "inf": "Linf"}
# Solo para desarrollar mientras P2 publica outputs/p2/weights.csv. NO son resultados finales.
PROVISIONAL_WEIGHTS = pd.Series([0.25, 0.10, 0.15, 0.10, 0.20, 0.20], index=CRITERIA, name="weight")
TIE_DECIMALS = 12


def _validate(p1, weights, directions):
    for name, labels in (("p1.index", p1.index), ("p1.columns", p1.columns),
                         ("weights", weights.index), ("directions", directions.index)):
        if labels.duplicated().any():
            raise ValueError(f"Etiquetas duplicadas en {name}")
    if p1.empty or set(weights.index) != set(p1.columns) or set(directions.index) != set(p1.columns):
        raise ValueError("Los criterios de p1, weights y directions deben coincidir")
    values = p1.astype(float)
    w = weights.astype(float).reindex(p1.columns)
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("p1 contiene valores nulos o no finitos")
    if not np.isfinite(w.to_numpy()).all() or (w < 0).any() or not np.isclose(w.sum(), 1, rtol=0, atol=1e-8):
        raise ValueError("Los pesos deben ser finitos, no negativos y sumar 1")
    d = directions.reindex(p1.columns)
    if not d.isin(["min", "max"]).all():
        raise ValueError("Cada dirección debe ser 'min' o 'max'")
    return values, w, d


def ideal_antiideal(p1, directions):
    """Mejor (ideal) y peor (antiideal) valor observado de cada criterio."""
    d = directions.reindex(p1.columns)
    is_max = d.eq("max")
    return pd.DataFrame({
        "direction": d,
        "ideal": p1.max().where(is_max, p1.min()),
        "antiideal": p1.min().where(is_max, p1.max()),
    }).rename_axis("id")


def deviations(p1, directions):
    """d_ij = (ideal - x) / (ideal - antiideal), en [0, 1]. Criterio constante: 0."""
    ref = ideal_antiideal(p1, directions)
    span = ref.ideal.astype(float) - ref.antiideal.astype(float)
    d = (ref.ideal.astype(float) - p1.astype(float)) / span.replace(0, np.nan)
    return d.fillna(0.0).abs()  # el cociente nunca es negativo; abs() elimina -0.0


def rank_compromise(p1, weights, directions, metric):
    """Ranking por distancia al ideal (menor es mejor). metric: 1, 2 o 'inf'."""
    if metric not in METRICS:
        raise ValueError("metric debe ser 1, 2 o 'inf'")
    values, w, d = _validate(p1, weights, directions)
    wd = deviations(values, d).mul(w, axis=1)
    if metric == "inf":
        score = wd.max(axis=1)
    else:
        score = wd.pow(metric).sum(axis=1).pow(1 / metric)
    out = pd.DataFrame({"id": values.index, "score": score.to_numpy()})
    out["_key"] = out.score.round(TIE_DECIMALS)  # empates numéricos: desempata el ID
    out = out.sort_values(["_key", "id"]).drop(columns="_key").reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1)
    return out


def all_rankings(p1, weights, directions):
    tables = [rank_compromise(p1, weights, directions, m).assign(metric=LABELS[m]) for m in METRICS]
    return pd.concat(tables, ignore_index=True)[["id", "metric", "score", "rank"]]


def comparison_table(rankings, ahp=None):
    """Posiciones por alternativa. Solo compara posiciones: score AHP y distancias no son comparables."""
    table = rankings.pivot(index="id", columns="metric", values="rank")[list(LABELS.values())]
    table.columns = [f"rank_{c}" for c in table.columns]
    if ahp is not None:
        ahp = ahp.set_index("id")
        if set(ahp.index) != set(table.index):
            raise ValueError("El ranking AHP no tiene las mismas alternativas")
        table.insert(0, "rank_AHP", ahp["rank"].reindex(table.index))
        for label in LABELS.values():
            table[f"AHP_minus_{label}"] = table["rank_AHP"] - table[f"rank_{label}"]
    return table.reset_index()


def load_p2(root=ROOT):
    """Devuelve (pesos, ranking_ahp, es_provisional)."""
    folder = Path(root) / "outputs" / "p2"
    w_file, r_file = folder / "weights.csv", folder / "ahp_ranking.csv"
    if w_file.exists() != r_file.exists():
        raise FileNotFoundError("P2 está incompleto: se requieren weights.csv y ahp_ranking.csv")
    if not w_file.exists():
        return PROVISIONAL_WEIGHTS.copy(), None, True
    weights = pd.read_csv(w_file, encoding="utf-8-sig").set_index("id")["weight"]
    return weights, pd.read_csv(r_file, encoding="utf-8-sig"), False


def _plot_ranks(table, path, note):
    cols = [c for c in table.columns if c.startswith("rank_")]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for _, row in table.iterrows():
        ax.plot(range(len(cols)), [row[c] for c in cols], marker="o", linewidth=2, label=row["id"])
    ax.set_xticks(range(len(cols)), [c.removeprefix("rank_") for c in cols])
    ax.set_yticks(range(1, len(table) + 1))
    ax.invert_yaxis()
    ax.set_ylabel("Posición (1 = mejor)")
    ax.set_title("Posición de cada alternativa por método" + note, loc="left")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_deviations(wd, path, note):
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    wd.plot.bar(stacked=True, ax=ax, colormap="viridis", rot=0)
    ax.set_xlabel("")
    ax.set_ylabel("Desviación ponderada (la altura total es L1)")
    ax.set_title("Qué criterios alejan a cada alternativa del ideal" + note, loc="left", fontsize=11)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run_p3(root=ROOT):
    """Genera las salidas de P3. Sin P2, escribe en outputs/p3/provisional/."""
    root = Path(root)
    p1, directions = load_inputs(root / "data")
    weights, ahp, provisional = load_p2(root)
    out = root / "outputs" / "p3" / ("provisional" if provisional else "")
    out.mkdir(parents=True, exist_ok=True)

    ref = ideal_antiideal(p1, directions)
    dev = deviations(p1, directions)
    rankings = all_rankings(p1, weights, directions)
    table = comparison_table(rankings, ahp)

    ref.to_csv(out / "ideal_antiideal.csv", encoding="utf-8")
    dev.to_csv(out / "deviations.csv", encoding="utf-8")
    rankings.to_csv(out / "compromise_ranking.csv", index=False, encoding="utf-8")
    table.to_csv(out / "comparison.csv", index=False, encoding="utf-8")
    note = " (PESOS DE PRUEBA)" if provisional else ""
    _plot_ranks(table, out / "ranking_comparison.png", note)
    _plot_deviations(dev.mul(weights.reindex(dev.columns), axis=1), out / "weighted_deviations.png", note)
    return {"weights": weights, "reference": ref, "deviations": dev, "rankings": rankings,
            "comparison": table, "provisional": provisional, "output_dir": out}


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    result = run_p3()
    if result["provisional"]:
        print("AVISO: faltan los archivos de P2. Resultados con PESOS DE PRUEBA.")
    print(result["rankings"].to_string(index=False))
    print(result["comparison"].to_string(index=False))
