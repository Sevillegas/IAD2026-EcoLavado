"""AHP jerárquico: preferencias, consistencia y ranking reutilizable."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {'goal': ['C1','C2','C3'], 'C1': ['Z1','Z2'], 'C2': ['Z3','Z4'], 'C3': ['Z5','Z6']}
CRITERIA = [f'Z{i}' for i in range(1,7)]
RI = {1:0., 2:0., 3:.58, 4:.90, 5:1.12, 6:1.24, 7:1.32, 8:1.41, 9:1.45, 10:1.49}


def load_pairwise(path=ROOT/'data'/'ahp_pairwise.json'):
    """Leer matrices ordenadas según GROUPS; no incluye los pesos calculados."""
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))['matrices']


def priority_vector(matrix):
    """Autovector principal normalizado de una matriz positiva recíproca."""
    a = np.asarray(matrix, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or not a.shape[0]:
        raise ValueError('La matriz debe ser cuadrada y no vacía')
    if not np.isfinite(a).all() or (a <= 0).any():
        raise ValueError('Comparaciones deben ser positivas y finitas')
    if not np.allclose(np.diag(a), 1, rtol=0, atol=1e-10) or not np.allclose(a*a.T, 1, rtol=1e-9, atol=1e-10):
        raise ValueError('Matriz no recíproca o diagonal distinta de 1')
    eigenvalues, eigenvectors = np.linalg.eig(a)
    i = int(np.argmax(eigenvalues.real))
    v = eigenvectors[:,i].real
    if v.sum() < 0:
        v = -v
    if (v <= 0).any():
        raise ValueError('Autovector principal no positivo')
    return v / v.sum(), float(eigenvalues[i].real)


def consistency(matrix):
    """CI y CR; CR=None cuando RI=0. No aplica límite Saaty a matrices de alternativas."""
    w, lam = priority_vector(matrix)
    n = len(w)
    if n not in RI:
        raise ValueError('No se dispone de RI para esta dimensión')
    ci = max(0., (lam-n)/(n-1)) if n > 1 else 0.
    cr = ci/RI[n] if RI[n] else None
    return {'n':n,'lambda_max':lam,'CI':ci,'RI':RI[n],'CR':cr,'consistent':cr is None or cr <= .10 + 1e-12}


def weight_details(pairwise):
    """Retorna pesos globales, tabla de prioridades locales y consistencia de juicios."""
    if set(pairwise) != set(GROUPS):
        raise ValueError('Se requieren matrices goal, C1, C2, C3')
    local, rows, diagnostics = {}, [], []
    scale = np.array([1/i for i in range(9,1,-1)] + list(range(1,10)), dtype=float)
    for group, labels in GROUPS.items():
        a = np.asarray(pairwise[group], dtype=float)
        if a.shape != (len(labels),len(labels)):
            raise ValueError(f'Dimensión incorrecta en {group}')
        w, _ = priority_vector(a)
        if not np.isclose(a[...,None], scale, rtol=1e-9, atol=1e-10).any(axis=-1).all():
            raise ValueError(f'Juicio fuera de escala Saaty en {group}')
        info = consistency(a)
        diagnostics.append({'matrix':group,**info})
        local[group] = pd.Series(w,index=labels)
        rows.extend({'matrix':group,'id':label,'local_weight':float(wi)} for label,wi in zip(labels,w))
    weights = pd.Series({z:float(local['goal'][c]*local[c][z]) for c in GROUPS['goal'] for z in GROUPS[c]},name='weight').rename_axis('id')
    return weights, pd.DataFrame(rows), pd.DataFrame(diagnostics)


def compute_weights(pairwise):
    """Contrato: Series indexada Z1–Z6. Rechaza CR>0.10; usar weight_details para diagnosticar."""
    w, _, info = weight_details(pairwise)
    if not info.consistent.all():
        raise ValueError('Juicios inconsistentes: revisar CR antes de usar pesos')
    return w


def _validate_inputs(p1, directions):
    if not isinstance(p1,pd.DataFrame) or p1.empty or p1.index.has_duplicates or p1.columns.has_duplicates or p1.index.isna().any():
        raise ValueError('Matriz P1 inválida')
    if set(p1.columns) != set(CRITERIA):
        raise ValueError('Se requieren criterios Z1–Z6')
    if not isinstance(directions,pd.Series) or directions.index.has_duplicates or set(directions.index) != set(p1.columns) or not directions.isin(['min','max']).all():
        raise ValueError('Direcciones inválidas')
    if not all(pd.api.types.is_numeric_dtype(p1[c]) and not pd.api.types.is_bool_dtype(p1[c]) for c in p1.columns):
        raise ValueError('P1 debe ser numérica')
    a = p1.to_numpy(dtype=float)
    if not np.isfinite(a).all() or (a <= 0).any():
        raise ValueError('P1 debe contener valores positivos finitos')


def alternative_priorities(p1, directions):
    """Matrices aij=xi/xj (max), xj/xi (min); prioridad exacta por normalización."""
    _validate_inputs(p1,directions)
    result = pd.DataFrame(index=p1.index)
    for z in CRITERIA:
        x = p1[z].astype(float)
        # Escalamiento evita overflow al calcular 1/x o sumar valores grandes.
        v = x/x.max() if directions[z]=='max' else x.min()/x
        result[z] = v/v.sum()
    result.index.name = 'id'
    return result


def alternative_matrices(p1,directions):
    """Matrices de comparación por razón; filas y columnas en orden de p1.index."""
    _validate_inputs(p1,directions)
    out={}
    for z in CRITERIA:
        x=p1[z].to_numpy(dtype=float)
        a=x[:,None]/x[None,:] if directions[z]=='max' else x[None,:]/x[:,None]
        out[z]=pd.DataFrame(a,index=p1.index,columns=p1.index)
    return out


def rank_ahp(p1, weights, directions):
    """Contrato: DataFrame id, score, rank; mayor score mejor; empate exacto por ID."""
    p = alternative_priorities(p1,directions)
    if not isinstance(weights,pd.Series) or weights.index.has_duplicates or set(weights.index)!=set(p.columns):
        raise ValueError('Pesos deben estar indexados por Z1–Z6')
    w = weights.reindex(p.columns).to_numpy(dtype=float)
    if not np.isfinite(w).all() or (w <= 0).any() or not np.isclose(w.sum(),1,rtol=0,atol=1e-9):
        raise ValueError('Pesos positivos, finitos y con suma 1 requeridos')
    scores = p.to_numpy() @ w
    result = pd.DataFrame({'id':p.index,'score':scores}).sort_values(['score','id'],ascending=[False,True]).reset_index(drop=True)
    result['rank'] = np.arange(1,len(result)+1)
    return result
