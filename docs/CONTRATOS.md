# Contratos comunes
- P1: DataFrame índice id A1–A5, columnas Z1–Z6; directions y weights son Series indexadas por Z1–Z6.
- load_inputs(path) retorna p1, directions. build_p1(alternatives, metadata) calcula Z6 = kWh/ciclo × 208 × 0.20.
- Rankings: DataFrame con id, score, rank. AHP descendente, compromiso ascendente; empate por ID.
- P2: compute_weights(pairwise), rank_ahp(p1, weights, directions). Acordar salida auxiliar de consistencia.
- P3: rank_compromise(p1, weights, directions, metric), metric 1, 2 o "inf".
- P4: run_sensitivity(p1, directions, ranker, seed=42), generate_prices(seed=42), fit_predict (firma por acordar).
- P4 genera 20 juegos de pesos y 500 precios sintéticos según la guía. Híbrido: modificar únicamente Z1 y conservar pesos originales.
- P1 valida presupuesto, capacidad, IDs, tipos, positividad y ausencia de nulos; congela los datos con el equipo.
- Orden final: datos → AHP → compromiso → sensibilidad → regresión → AHP híbrido.
- App conceptual: preferencias, resultados y predicción. No requiere frontend funcional.

## Actualización P1
- Matriz v1 candidata a congelación: mismos valores de la guía, aprobación del equipo pendiente.
- `load_inputs(path)` reconstruye P1 desde las fuentes; `export_p1(path)` escribe CSV. `path` apunta a la carpeta data. No redondear cálculos internos.
- `python run_all.py --p1-only` ejecuta la etapa de datos y figuras; integración final pendiente de módulos P2–P4 y firma definitiva de regresión.
- No modificar las columnas, índices ni valores comunes sin acuerdo. Factor de emisión ilustrativo, no oficial.
