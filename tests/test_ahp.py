"""Pruebas del módulo AHP y sus contratos con P3/P4."""
import numpy as np
import pandas as pd
import pytest
from ecolavado.data import load_inputs
from ecolavado.ahp import (GROUPS, load_pairwise, priority_vector, consistency,
                            weight_details, compute_weights, alternative_priorities,
                            alternative_matrices, rank_ahp)

@pytest.fixture
def inputs():
    p,d=load_inputs(); return p,compute_weights(load_pairwise()),d


def test_known_eigenvector():
    a=np.array([[1,2,4],[.5,1,2],[.25,.5,1]])
    w,lam=priority_vector(a)
    assert np.allclose(w,[4/7,2/7,1/7]); assert lam==pytest.approx(3)
    assert consistency(a)['CR']==pytest.approx(0,abs=1e-12)


def test_two_by_two():
    assert consistency([[1,3],[1/3,1]])['CR'] is None
    assert np.allclose(priority_vector([[1,3],[1/3,1]])[0],[.75,.25])

@pytest.mark.parametrize('matrix', [[[1,2],[2,1]], [[1,0],[0,1]], [[2,1],[1,1]], [[1,2,3],[1,1,1]], [[1,float('nan')],[1,1]]])
def test_invalid_matrix(matrix):
    with pytest.raises(ValueError): priority_vector(matrix)


def test_weights_hierarchy():
    matrices=load_pairwise(); w,local,info=weight_details(matrices)
    assert list(w.index)==[f'Z{i}' for i in range(1,7)]
    assert w.name=='weight' and w.index.name=='id'
    assert w.sum()==pytest.approx(1) and (w>0).all()
    assert np.allclose(local.groupby('matrix').local_weight.sum(),1)
    assert info.consistent.all(); assert info.loc[info.matrix=='goal','CR'].iloc[0]==pytest.approx(.007933,abs=1e-6)
    for c in GROUPS['goal']:
        parent=local.loc[(local.matrix=='goal')&(local.id==c),'local_weight'].iloc[0]
        assert w[GROUPS[c]].sum()==pytest.approx(parent)


def test_inconsistent_judgments():
    a=load_pairwise(); a['goal']=[[1,9,1/9],[1/9,1,9],[9,1/9,1]]
    assert not consistency(a['goal'])['consistent']
    with pytest.raises(ValueError,match='inconsistentes'): compute_weights(a)


def test_out_of_scale():
    a=load_pairwise(); a['C1']=[[1,10],[.1,1]]
    with pytest.raises(ValueError,match='Saaty'): compute_weights(a)


def test_missing_group():
    a=load_pairwise(); del a['C3']
    with pytest.raises(ValueError): compute_weights(a)


def test_priorities_directions(inputs):
    p,w,d=inputs; a=alternative_priorities(p,d)
    assert np.allclose(a.sum(),1)
    for z in p:
        expected=p[z].idxmax() if d[z]=='max' else p[z].idxmin()
        assert a[z].idxmax()==expected


def test_ratio_matrices_equivalent(inputs):
    p,w,d=inputs; a=alternative_priorities(p,d)
    for z,m in alternative_matrices(p,d).items():
        assert np.allclose(m.to_numpy()*m.to_numpy().T,1)
        assert np.allclose(priority_vector(m)[0],a[z]); assert consistency(m)['CR']==pytest.approx(0,abs=1e-12)


def test_scale_invariance(inputs):
    p,w,d=inputs; q=p.copy(); q['Z1']=q['Z1']*2
    pd.testing.assert_frame_equal(alternative_priorities(p,d),alternative_priorities(q,d))


def test_rank_contract(inputs):
    p,w,d=inputs; r=rank_ahp(p,w,d)
    assert list(r.columns)==['id','score','rank']; assert r.id.tolist()==['A4','A2','A3','A5','A1']
    assert r['rank'].tolist()==list(range(1,6)); assert r.score.sum()==pytest.approx(1)
    assert r.score.is_monotonic_decreasing
    assert r.score.iloc[0]==pytest.approx(.251442,abs=1e-6)


def test_label_alignment(inputs):
    p,w,d=inputs; r=rank_ahp(p,w,d)
    pd.testing.assert_frame_equal(r,rank_ahp(p.iloc[::-1,::-1],w.iloc[::-1],d.iloc[::-1]))


def test_tie_by_id(inputs):
    p,w,d=inputs; q=p.loc[['A2','A1']].copy(); q.loc['A2']=q.loc['A1']
    assert rank_ahp(q,w,d).id.tolist()==['A1','A2']

@pytest.mark.parametrize('value',[0,-1,np.nan,np.inf])
def test_invalid_values(inputs,value):
    p,w,d=inputs; p=p.astype(float); p.loc['A1','Z1']=value
    with pytest.raises(ValueError): rank_ahp(p,w,d)

@pytest.mark.parametrize('case',['negative','sum','missing','duplicate','nan'])
def test_invalid_weights(inputs,case):
    p,w,d=inputs; w=w.copy()
    if case=='negative': w.iloc[0]=-1
    elif case=='sum': w*=2
    elif case=='missing': w=w.iloc[:-1]
    elif case=='duplicate': w.index=['Z1']*6
    else: w.iloc[0]=np.nan
    with pytest.raises(ValueError): rank_ahp(p,w,d)


def test_bad_direction(inputs):
    p,w,d=inputs; d=d.copy(); d['Z1']='bad'
    with pytest.raises(ValueError): rank_ahp(p,w,d)


def test_hybrid_reuse(inputs):
    p,w,d=inputs; q=p.copy(); q.loc['A4','Z1']=2000000
    saved=w.copy(); a=rank_ahp(q,w,d); b=rank_ahp(p,w,d)
    assert a.set_index('id').loc['A4','score']>b.set_index('id').loc['A4','score']
    pd.testing.assert_series_equal(w,saved)


def test_exports(tmp_path,inputs):
    import shutil
    from ecolavado.data import ROOT
    from ecolavado.ahp_outputs import generate_ahp_outputs
    shutil.copytree(ROOT/'data',tmp_path/'data'); w,_,r=generate_ahp_outputs(tmp_path)
    out=tmp_path/'outputs'/'p2'; saved=pd.read_csv(out/'weights.csv',index_col='id')['weight']
    pd.testing.assert_series_equal(saved,w,check_exact=False,rtol=1e-14)
    assert set(pd.read_csv(out/'ahp_ranking.csv').id)==set(r.id)
    for name in ['pairwise.json','alternative_pairwise.json','consistency.csv','local_weights.csv','ahp_priorities.csv','ahp_contributions.csv','weights.png','ahp_ranking.png']:
        assert (out/name).stat().st_size>0
