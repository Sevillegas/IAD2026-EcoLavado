# IAD2026-EcoLavado
Proyecto académico de Introducción al Análisis de Decisiones. Selección sostenible de lavadoras con cinco perfiles sintéticos. Módulos P1 a P4 integrados en `run_all.py`.

## Ejecutar P1 desde la raíz (Windows PowerShell)
```powershell
python -m venv .venv_p1
.\.venv_p1\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
python run_all.py --p1-only
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_data.ipynb
```
Si el entorno ya existe, omitir creación e instalación. Seleccionar `.venv_p1` como intérprete/kernel de VS Code. Python 3.13.9 utilizado por P1 en Windows; la guía sugería 3.11. Los requisitos originales permanecen sin fijar; `requirements-p1-tested.txt` registra las versiones instaladas por P1 según su terminal (verificar con `pip check`).

## Contratos y ramas
Consultar `docs/CONTRATOS.md`. `load_inputs()` retorna DataFrame 5×6 y Series de direcciones; `export_p1()` regenera el CSV. `run_all.py --p1-only` genera matriz y figuras. Sin bandera, `run_all.py` ejecuta todo el flujo.
- main: entrega estable; develop: integración.
- p1-data-design: datos, diseño, orquestación.
- p2-ahp, p3-compromise, p4-sensitivity-regression: módulos independientes.
Cada integrante crea su rama desde develop actualizado y abre PR hacia develop. No subir entornos ni secretos. Datos v1 candidatos a congelación con aprobación del equipo; cambios posteriores requieren acuerdo. Confirmar autorización de cuatro integrantes con la docente.

## Ejecución completa
```powershell
python run_all.py
```
Ejecuta en orden datos (P1), pesos y AHP (P2), programación de compromiso (P3), y sensibilidad, regresión y AHP híbrido (P4), y regenera `outputs/`. Al repetirlo, los CSV y las imágenes pueden mostrar diferencias mínimas de redondeo (del orden de 1e-16) según la versión de las librerías. Los rankings no cambian.

## Salidas
`data/p1.csv`, `outputs/p1/price.png`, `emissions.png`, `hierarchy.png`, `app_mockup.png`, `notebooks/01_data.ipynb` y `report/p1.md`. Datos sintéticos sin validación comercial; factor de emisión ilustrativo. Los resultados de cada método están en `outputs/p2`, `outputs/p3` y `outputs/p4`.
