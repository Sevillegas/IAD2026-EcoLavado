import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from ecolavado.data import build_p1, load_inputs, export_p1, validate_criteria

DATA = Path(__file__).resolve().parents[1]/'data'

@pytest.fixture
def inputs():
    return pd.read_csv(DATA/'alternatives.csv'), json.loads((DATA/'metadata.json').read_text(encoding='utf-8'))


def test_shape_order_directions():
    p,d = load_inputs(DATA)
    assert p.shape == (5,6)
    assert p.index.tolist() == ['A1','A2','A3','A4','A5']
    assert p.columns.tolist() == d.index.tolist() == ['Z1','Z2','Z3','Z4','Z5','Z6']
    assert d.tolist() == ['min','max','max','min','min','min']
    assert np.isfinite(p.to_numpy()).all()
    assert (p > 0).all().all()


def test_emissions():
    p,_ = load_inputs(DATA)
    np.testing.assert_allclose(p.Z6, [35.36,18.72,24.96,14.56,32.448], rtol=0, atol=1e-10)


def test_saved_matrix():
    p,_ = load_inputs(DATA)
    pd.testing.assert_frame_equal(p,pd.read_csv(DATA/'p1.csv',index_col='id'),check_dtype=False)


def test_order_independent(inputs):
    a,m = inputs
    pd.testing.assert_frame_equal(build_p1(a,m),build_p1(a.iloc[::-1],m))


@pytest.mark.parametrize('column,value', [('price_cop',2800001),('capacity_kg',7),('kwh_cycle',0),('water_l_cycle',np.nan),('noise_db',np.inf),('warranty_months',-1),('id','A2'),('id','A9'),('name',' '),('price_cop',100.5)])
def test_invalid_alternative(inputs,column,value):
    a,m = inputs
    a[column] = a[column].astype(object)
    a.loc[0,column] = value
    with pytest.raises(ValueError):
        build_p1(a,m)


@pytest.mark.parametrize('key,value',[('cycles_per_year',1.5),('emission_factor',0),('seed',-1),('budget_cop',float('inf')),('min_capacity_kg',True)])
def test_invalid_metadata(inputs,key,value):
    a,m = inputs
    m[key]=value
    with pytest.raises(ValueError):
        build_p1(a,m)


def test_missing_column(inputs):
    a,m=inputs
    with pytest.raises(ValueError):
        build_p1(a.drop(columns='kwh_cycle'),m)


@pytest.mark.parametrize('column,value',[('direction','max'),('parent','C3'),('unit','USD'),('column','Z2')])
def test_invalid_criteria(column,value):
    c=pd.read_csv(DATA/'criteria.csv')
    c.loc[0,column]=value
    with pytest.raises(ValueError):
        validate_criteria(c)


def test_export(tmp_path):
    import shutil
    for name in ('alternatives.csv','criteria.csv','metadata.json'):
        shutil.copy(DATA/name,tmp_path/name)
    p=export_p1(tmp_path)
    pd.testing.assert_frame_equal(p,pd.read_csv(tmp_path/'p1.csv',index_col='id'),check_dtype=False)
