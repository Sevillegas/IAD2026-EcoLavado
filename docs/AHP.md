# AHP — Sebastián Villegas

Responsable: Sebastián Villegas. Rama: `sebastian-villegas-ahp`. Se conservan los nombres de archivos `02_ahp.ipynb`, `report/p2.md` y `outputs/p2/` por compatibilidad con la guía y los otros módulos; no designan una persona nueva.

## Ejecutar desde la raíz
Con el entorno `.venv_p1` activo, sin reinstalar dependencias si `pip check` funciona:

```powershell
python -m pip check
python -m pytest -v
python -m ecolavado.ahp_outputs
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/02_ahp.ipynb
```

`data/ahp_pairwise.json` es la fuente de los juicios (hipotéticos, pendientes de aprobación del equipo). No editar manualmente los CSV derivados. Si se modifican juicios, regenerar salidas y notebook, revisar consistencia y avisar al equipo. La matriz P1 y sus parámetros no cambian.

## Contrato para compromiso, sensibilidad y regresión

```python
from ecolavado.data import load_inputs
from ecolavado.ahp import load_pairwise, compute_weights, rank_ahp
p1, directions = load_inputs('data')
weights = compute_weights(load_pairwise())
ranking = rank_ahp(p1, weights, directions)
```

- `compute_weights(pairwise)` recibe diccionario de matrices numéricas con claves `goal`, `C1`, `C2`, `C3`. Orden respectivamente C1–C3, Z1–Z2, Z3–Z4, Z5–Z6. Devuelve Series con índice `id` Z1–Z6, nombre `weight`, positiva y suma 1. Rechaza juicios con CR > 0,10; `weight_details` devuelve pesos, prioridades locales y diagnóstico para revisión.
- `rank_ahp(p1, weights, directions)` devuelve DataFrame `id,score,rank`; descendente por score; empate exacto por ID. Acepta matriz positiva con columnas Z1–Z6 y alternativas con IDs únicos (incluido subconjunto factible); alinea pesos y direcciones por etiqueta. Pesos estrictamente positivos y normalizados. P4 debe conservar los pesos base para el híbrido y usar la misma función; verificar factibilidad antes de llamar al ranking porque este no aplica restricciones de compra.
- Alternativamente cargar `pd.read_csv('outputs/p2/weights.csv', index_col='id')['weight']`. CSV sin redondeo deliberado (17 cifras significativas). `outputs/p2/ahp_ranking.csv` proporciona el ranking base para la comparación. No usar porcentajes redondeados del informe.
- No se modifica `run_all.py` ni README compartido para evitar conflictos. El orquestador actual conserva `--p1-only`; la integración final debe llamar a `generate_ahp_outputs()` de `ecolavado.ahp_outputs`, antes de compromiso y sensibilidad/regresión. El README de P1 puede seguir indicando AHP pendiente hasta esa integración.

## Convención y alcance
Autovector principal; RI=0,58 para n=3; CR≤0,10. Para n=2 el CR no aplica. Comparación de alternativas por razón directa/inversa de datos positivos. Estas razones no son juicios lingüísticos de Saaty, por lo que no se truncan a 9. La convención coincide con la guía interna, no se ha contrastado con la plantilla docente (no disponible). Datos sintéticos y juicios ilustrativos: validar con equipo antes de congelar. AHP compensatorio; no representa probabilidades de compra ni una medición real de preferencias. La regresión, compromiso y sensibilidad se mantienen en manos de sus responsables.
