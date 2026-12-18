import numpy as np
from src.part3_advanced import dm_hac, holm, block_ci, FOLDS, GROUPS, N_DEV

def test_holm():
    np.testing.assert_allclose(holm([.04,.001,.02]),[.04,.003,.04])

def test_dm_sign():
    rng=np.random.default_rng(42)
    d=rng.normal(.1,.2,1000)
    stat,p=dm_hac(d)
    neg,other=dm_hac(-d)
    assert stat>0 and p<.05 and np.isclose(neg,-stat) and np.isclose(p,other)

def test_constant_dm_undefined():
    assert np.isnan(dm_hac(np.ones(100))[1])

def test_bootstrap_deterministic():
    x=np.arange(200,dtype=float); folds=np.repeat([1,2],100)
    a=block_ci(x,folds,24,100)
    np.testing.assert_allclose(a,block_ci(x,folds,24,100))
    assert a[0]<x.mean()<a[1]

def test_split_groups():
    assert [len(v) for v in GROUPS.values()]==[14,17,38,40]
    assert FOLDS[-1][-1]==N_DEV
    assert all(stop-start==624 for start,stop in FOLDS)
