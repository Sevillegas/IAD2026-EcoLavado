# IAD2026-EcoLavado
Proyecto de Introducción al Análisis de Decisiones. Datos sintéticos provisionales; validar y congelar con el equipo.

## Instalación (Windows PowerShell)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
python run_all.py
```
Abrir la raíz en VS Code. Seleccionar el intérprete .venv para los notebooks.

## Ramas
- main: entrega final
- develop: integración
- p1-data-design: datos, diseño y orquestación
- p2-ahp: pesos y AHP
- p3-compromise: programación de compromiso
- p4-sensitivity-regression: sensibilidad y regresión

Este ZIP no contiene historial Git. Si ya creaste el repositorio remoto, clónalo y copia el contenido de esta carpeta en su raíz, conservando .git. Crea develop desde main y publica la base mediante PR de p1-data-design; después crea las ramas de los compañeros desde develop actualizado. No subas .venv.

## Estado inicial
CSV y JSON precargados de la guía. Los módulos, pruebas, notebooks y secciones son plantillas pendientes de desarrollo. run_all.py solo verifica presencia de entradas por ahora. Consultar docs/CONTRATOS.md. Los datos y factor de emisión no son mediciones comerciales ni oficiales. Confirmar modalidad de cuatro integrantes con el profesor.
