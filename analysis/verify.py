from pathlib import Path
import numpy as np
import pandas as pd

base = Path(__file__).resolve().parent
data = pd.read_csv(base.parent / 'data/milk.csv')
results = base / 'results'
split = pd.read_csv(results / 'split.csv').set_index('row_id')
assert list(split.index) == list(range(245))
assert sorted(split.fold.unique()) == [-1,0,1,2,3,4]
test = split.index[split.fold == -1]
assert len(test) == 74
metrics = pd.read_csv(results / 'metrics.csv')
assert list(metrics.target) == list(data.columns[-7:])
for m in metrics.itertuples():
    def read(kind):
        return pd.read_csv(results / f'{m.target}_{kind}.csv')
    p = read('pred').set_index('row_id')
    h = read('shap').set_index('row_id')
    assert p.index.equals(h.index) and sorted(p.index) == list(test)
    assert h.shape == (74,31)
    np.testing.assert_allclose(h.sum(axis=1),p.prediction,atol=1e-7)
    np.testing.assert_allclose(data.loc[p.index,m.target],p.actual)
    e = p.actual-p.prediction
    np.testing.assert_allclose([1-e.pow(2).sum()/((p.actual-p.actual.mean())**2).sum(),np.sqrt(e.pow(2).mean()),e.abs().mean()],[m.r2,m.rmse,m.mae])
    best = read('search').sort_values('cv',ascending=False).iloc[0]
    for key in ['C','gamma','epsilon','cv']:
        np.testing.assert_allclose(best[key],getattr(m,key))
print('Verified 7 targets, 518 predictions, selected parameters and SHAP sums.')
