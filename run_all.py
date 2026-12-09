"""Orquestador del proyecto EcoLavado: datos -> AHP -> compromiso -> sensibilidad -> regresión -> AHP híbrido -> esquema de la app."""
import argparse
import time

import matplotlib
matplotlib.use("Agg")

from ecolavado.ahp_outputs import generate_ahp_outputs
from ecolavado.compromise import run_p3
from ecolavado.data import ROOT, export_p1, load_inputs
from ecolavado.p1_outputs import generate_app_mockup, generate_figures
from ecolavado.regression import run_p4_pipeline


def stage_p1():
    export_p1(ROOT / "data")
    p1, directions = load_inputs(ROOT / "data")
    generate_figures(ROOT)
    print(p1.to_string())
    print("Direcciones:", directions.to_dict())


def stage_p2():
    weights, diagnostics, ranking = generate_ahp_outputs(ROOT)
    print("Pesos globales:\n" + weights.to_string())
    print("Ranking AHP:\n" + ranking.to_string(index=False))


def stage_p3():
    result = run_p3(ROOT)
    if result["provisional"]:
        raise RuntimeError("P3 usó pesos de prueba: faltan los archivos de P2 en outputs/p2/")
    print(result["comparison"].to_string(index=False))


def stage_p4():
    # Sensibilidad (20 escenarios), regresión de precios y AHP híbrido, con el ranker oficial de P2.
    run_p4_pipeline(seed=42)


def stage_app():
    # Esquema de la app con los resultados reales de P2 a P4 (debe ir después de ellos).
    generate_app_mockup(ROOT)


STAGES = [
    ("P1 datos y figuras", stage_p1),
    ("P2 pesos y AHP", stage_p2),
    ("P3 programación de compromiso", stage_p3),
    ("P4 sensibilidad, regresión y AHP híbrido", stage_p4),
    ("App esquema de tres pantallas con resultados", stage_app),
]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p1-only", action="store_true", help="Ejecutar solamente la etapa de datos (P1)")
    args = parser.parse_args(argv)
    stages = STAGES[:1] if args.p1_only else STAGES
    for name, func in stages:
        print(f"\n=== {name} ===")
        start = time.time()
        func()
        print(f"[ok] {name} ({time.time() - start:.1f} s)")
    print("\nEjecución completa: todas las salidas se regeneraron en outputs/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
