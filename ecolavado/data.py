"""P1: inputs comunes y matriz de pagos reproducible."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

IDS = [f'A{i}' for i in range(1, 6)]
CRITERIA = [f'Z{i}' for i in range(1, 7)]
NUMERIC = ['price_cop', 'warranty_months', 'capacity_kg', 'noise_db', 'water_l_cycle', 'kwh_cycle']
DIRECTIONS = dict(zip(CRITERIA, ['min','max','max','min','min','min']))
ROOT = Path(__file__).resolve().parents[1]


def validate_metadata(metadata):
    for key in ('cycles_per_year','emission_factor','budget_cop','min_capacity_kg'):
        v = metadata.get(key)
        if isinstance(v, bool) or not isinstance(v, (int,float)) or not np.isfinite(v) or v <= 0:
            raise ValueError(f'Parámetro inválido: {key}')
    if not float(metadata['cycles_per_year']).is_integer():
        raise ValueError('Ciclos deben ser enteros')
    seed = metadata.get('seed')
    if type(seed) is not int or seed < 0:
        raise ValueError('Semilla inválida')


def validate_alternatives(alternatives, metadata):
    validate_metadata(metadata)
    required = ['id','name',*NUMERIC]
    if not set(required).issubset(alternatives.columns):
        raise ValueError('Columnas faltantes')
    df = alternatives[required].copy()
    if df.isna().any().any():
        raise ValueError('Valores nulos')
    if len(df) != 5 or df.id.duplicated().any() or set(df.id) != set(IDS):
        raise ValueError('Se requieren IDs únicos A1–A5')
    if not df.name.map(lambda x: isinstance(x,str) and bool(x.strip())).all():
        raise ValueError('Nombre inválido')
    for col in NUMERIC:
        if df[col].map(lambda x: isinstance(x,(bool,np.bool_))).any():
            raise ValueError(f'Booleano en {col}')
        df[col] = pd.to_numeric(df[col], errors='raise')
        if not np.isfinite(df[col]).all() or (df[col] <= 0).any():
            raise ValueError(f'Valor no positivo o no finito: {col}')
    for col in ('price_cop','warranty_months'):
        if (df[col] % 1 != 0).any():
            raise ValueError(f'Valor no entero: {col}')
    if (df.price_cop > metadata['budget_cop']).any():
        raise ValueError('Presupuesto excedido')
    if (df.capacity_kg < metadata['min_capacity_kg']).any():
        raise ValueError('Capacidad insuficiente')
    return df.set_index('id').loc[IDS]


def validate_criteria(criteria):
    required = ['id','parent','column','direction','unit']
    if not set(required).issubset(criteria.columns) or criteria[required].isna().any().any():
        raise ValueError('Criterios incompletos')
    if len(criteria) != 6 or criteria.id.duplicated().any() or set(criteria.id) != set(CRITERIA):
        raise ValueError('Se requieren IDs únicos Z1–Z6')
    c = criteria.set_index('id').loc[CRITERIA]
    if c.column.tolist() != CRITERIA or c.parent.tolist() != ['C1','C1','C2','C2','C3','C3']:
        raise ValueError('Jerarquía o columnas incorrectas')
    if c.direction.to_dict() != DIRECTIONS:
        raise ValueError('Direcciones incorrectas')
    if c.unit.tolist() != ['COP','meses','kg','dB(A)','L/ciclo','kg CO2e/año']:
        raise ValueError('Unidades incorrectas')
    return c.direction.copy()


def calculate_emissions(kwh_cycle, cycles_per_year, emission_factor):
    return kwh_cycle * cycles_per_year * emission_factor


def build_p1(alternatives, metadata):
    df = validate_alternatives(alternatives, metadata)
    p1 = df[NUMERIC[:5]].copy()
    p1.columns = CRITERIA[:5]
    p1['Z6'] = calculate_emissions(df.kwh_cycle, metadata['cycles_per_year'], metadata['emission_factor'])
    if not np.isfinite(p1.to_numpy(dtype=float)).all():
        raise ValueError('Matriz no finita')
    return p1


def load_inputs(path=ROOT/'data'):
    path = Path(path)
    a = pd.read_csv(path/'alternatives.csv', encoding='utf-8-sig')
    c = pd.read_csv(path/'criteria.csv', encoding='utf-8-sig')
    m = json.loads((path/'metadata.json').read_text(encoding='utf-8-sig'))
    return build_p1(a,m), validate_criteria(c)


def export_p1(path=ROOT/'data'):
    path = Path(path)
    p1, _ = load_inputs(path)
    p1.to_csv(path/'p1.csv', encoding='utf-8', float_format='%.12g', lineterminator='\n')
    return p1
