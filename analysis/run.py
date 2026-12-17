from pathlib import Path
import pandas as pd, numpy as np, json, hashlib, joblib, sys
from sklearn.model_selection import train_test_split,KFold,ParameterGrid
from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest,f_regression
from sklearn.svm import SVR
from search import optimize_continuous

root=Path(__file__).resolve().parent
src=Path(sys.argv[1]) if len(sys.argv)>1 else root.parent/'data/milk.csv'
assert hashlib.sha256(src.read_text(encoding='utf8').encode()).hexdigest()=='a3fb5d2b74ea17d06063bdbac2814d2973ee7dff35a6e871e1c6bd185d9bb62c'
df=pd.read_csv(src,encoding='utf8')
plan=dict(Milky='PSO',Fatty='AFSA',Cooked='SA',Oxidized='PSO',Sweet='AFSA',Fresh='PSO',Preference='Grid')
X=df.drop(columns=list(plan))
assert X.shape==(245,86) and np.isfinite(df.values).all()
out=root/'results'
out.mkdir(exist_ok=False)
train,test=train_test_split(np.arange(len(df)),test_size=.30,random_state=42)
folds=list(KFold(5,shuffle=True,random_state=42).split(train))
split=np.full(len(df),-1)
for k,(_,v) in enumerate(folds): split[train[v]]=k
pd.DataFrame(dict(row_id=df.index,fold=split)).to_csv(out/'split.csv',index=False)
summary=[]
for name,alg in plan.items():
    y=df[name].values
    def pipeline(p):
        return make_pipeline(StandardScaler(),SelectKBest(f_regression,k=30),SVR(kernel='rbf',**p))
    records=[]
    def evaluate(p):
        scores=[]
        for a,b in folds:
            m=pipeline(p).fit(X.iloc[train[a]],y[train[a]])
            scores.append(r2_score(y[train[b]],m.predict(X.iloc[train[b]])))
        records.append(dict(**p,cv=np.mean(scores),fold_scores=scores))
        return np.mean(scores)
    if alg=='Grid':
        for p in ParameterGrid(dict(C=[.1,1,5,10],gamma=[.0001,.001,.01,.1],epsilon=[.01,.1,.2])):
            evaluate(p)
    else:
        def objective(z):
            return evaluate(dict(C=10**(-1+3*z[0]),gamma=10**(-4+4*z[1]),epsilon=.001+.499*z[2]))
        optimize_continuous(alg,objective,3,6,8,42)
    pd.DataFrame(records).to_csv(out/(name+'_search.csv'),index=False)
    best=max(records,key=lambda r:r['cv'])
    params={k:best[k] for k in ['C','gamma','epsilon']}
    model=pipeline(params).fit(X.iloc[train],y[train])
    pred=model.predict(X.iloc[test])
    joblib.dump(model,out/(name+'.joblib'))
    pd.DataFrame(dict(row_id=test,actual=y[test],prediction=pred)).to_csv(out/(name+'_pred.csv'),index=False)
    summary.append(dict(target=name,algorithm=alg,**params,cv=best['cv'],r2=r2_score(y[test],pred),rmse=mean_squared_error(y[test],pred)**.5,mae=mean_absolute_error(y[test],pred)))
    print(name,summary[-1]['r2'],flush=True)
pd.DataFrame(summary).to_csv(out/'metrics.csv',index=False)

import shap
for name in plan:
    model=joblib.load(out/(name+'.joblib'))
    cols=X.columns[model[1].get_support()]
    Z=model[:2].transform(X)
    background=Z[np.random.default_rng(42).choice(train,12,replace=False)]
    exp=shap.PermutationExplainer(model[-1].predict,background,seed=42)
    values=exp(Z[test],max_evals=61*5,silent=True)
    np.testing.assert_allclose(values.base_values+values.values.sum(axis=1),model.predict(X.iloc[test]),atol=1e-7)
    table=pd.DataFrame(values.values,columns=cols,index=test)
    table.abs().mean().sort_values(ascending=False).to_csv(out/(name+'_importance.csv'),header=['mean_abs_shap'])
    table.insert(0,'base_value',values.base_values)
    table.to_csv(out/(name+'_shap.csv'),index_label='row_id')
    print('SHAP',name,flush=True)
