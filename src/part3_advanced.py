"""SmartWatt Part 3 extension: exploratory development-only analysis.
Run from repository root: python -m src.part3_advanced
"""
import argparse, json, hashlib, math, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sklearn, scipy, platform

N_DEV=2497
SEED=42
FOLDS=[(625,1249),(1249,1873),(1873,2497)]
A=['y_lag_1h','y_lag_2h','y_lag_3h','y_lag_6h','y_lag_12h','y_lag_24h','y_lag_168h','y_roll_mean_3h','y_roll_std_3h','y_roll_mean_6h','y_roll_std_6h','y_roll_mean_24h','y_roll_std_24h','y_change_1h']
B=['hour_sin','hour_cos','is_weekend']
C=[f'T{i}_lag_1h' for i in range(1,10)]+[f'RH_{i}_lag_1h' for i in range(1,10)]+['indoor_T_change_1h','indoor_RH_change_1h','T6_change_1h']
D=['lights_lag_1h_wh','lights_change_1h_wh']
GROUPS={'A':A,'AB':A+B,'ABC':A+B+C,'ABCD':A+B+C+D}
def pipe(model):
    return make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),model)
def locked_svr():
    return pipe(SVR(C=1.,epsilon=.01,gamma='scale'))
def specs():
    # New exploratory grid, not a recreation of Part 2's tuning.
    return {
      'LinearRegression':(LinearRegression(),{}),
      'Ridge':(Ridge(),{'alpha':[.1,1,10]}),
      'Lasso':(Lasso(max_iter=10000),{'alpha':[.001,.01,.1]}),
      'KNN':(KNeighborsRegressor(),{'n_neighbors':[5,15,30]}),
      'DecisionTree':(DecisionTreeRegressor(random_state=SEED),{'max_depth':[3,6,10]}),
      'RandomForest':(RandomForestRegressor(n_estimators=80,random_state=SEED,n_jobs=1),{'max_depth':[4,8,None]}),
      'GradientBoosting':(GradientBoostingRegressor(random_state=SEED,n_estimators=80),{'max_depth':[2,3,4]}),
      'SVR':(SVR(gamma='scale'),{'C':[.1,1,10],'epsilon':[.01,.1]}),
      'ExtraTrees':(ExtraTreesRegressor(n_estimators=80,random_state=SEED,n_jobs=1),{'max_depth':[4,8,None]}),
      'HistGradientBoosting':(HistGradientBoostingRegressor(random_state=SEED,max_iter=80,early_stopping=False),{'max_leaf_nodes':[7,15,31]})
    }
def load_dev(path):
    d=pd.read_csv(path,nrows=N_DEV)
    assert len(d)==N_DEV and d.target_hour.is_unique
    t=pd.to_datetime(d.target_hour)
    assert t.is_monotonic_increasing and (t.diff().iloc[1:]==pd.Timedelta(hours=1)).all()
    assert np.isfinite(d[['y_kwh']+GROUPS['ABCD']].to_numpy()).all()
    return d
def metrics(y,p):
    return dict(mae=mean_absolute_error(y,p),rmse=mean_squared_error(y,p)**.5,r2=r2_score(y,p))
def dm_hac(d,lag=24):
    """Two-sided asymptotic DM, Bartlett/Newey-West long-run variance.
    d = abs(error benchmark)-abs(error reference); positive favors reference.
    """
    d=np.asarray(d,float); n=len(d); z=d-d.mean()
    v=np.dot(z,z)/n
    for l in range(1,min(lag,n-1)+1):
        v+=2*(1-l/(lag+1))*np.dot(z[l:],z[:-l])/n
    if v<=1e-15: return np.nan,np.nan
    stat=d.mean()/np.sqrt(v/n)
    return stat,2*norm.sf(abs(stat))
def holm(p):
    p=np.asarray(p,float); out=np.full_like(p,np.nan); idx=np.flatnonzero(np.isfinite(p)); idx=idx[np.argsort(p[idx])]
    if len(idx): out[idx]=np.minimum(1,np.maximum.accumulate((len(idx)-np.arange(len(idx)))*p[idx]))
    return out
def block_ci(d,fold,block=24,reps=4000):
    """Fold-stratified circular block bootstrap, paired loss difference."""
    rng=np.random.default_rng(SEED); sums=np.zeros(reps); count=0
    for f in np.unique(fold):
        a=np.asarray(d)[fold==f]; n=len(a)
        starts=rng.integers(0,n,size=(reps,math.ceil(n/block)))
        ix=((starts[:,:,None]+np.arange(block))%n).reshape(reps,-1)[:,:n]
        sums+=a[ix].sum(axis=1); count+=n
    return np.quantile(sums/count,[.025,.975])
def acf(x,k):
    z=np.asarray(x)-np.mean(x)
    return np.array([np.dot(z[i:],z[:len(z)-i])/np.dot(z,z) for i in range(k+1)])
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,default=Path('part1_output/data/processed/hourly_features.csv')); ap.add_argument('--out',type=Path,default=Path('results/part3_advanced')); a=ap.parse_args()
    out=a.out; out.mkdir(parents=True,exist_ok=True)
    if (out/'provenance.json').exists(): raise FileExistsError('use a new output directory')
    d=load_dev(a.data); y=d.y_kwh.to_numpy(); pred=[]; scores=[]; params=[]; curves=[]; sensitivity=[]; ablation=[]
    def record(name,fold,tr,va,p,train_mae=np.nan,fit_s=np.nan,pred_s=np.nan):
        scores.append(dict(model=name,fold=fold,train_mae=train_mae,fit_s=fit_s,pred_s=pred_s,**metrics(y[va],p)))
        pred.extend(dict(model=name,fold=fold,target_hour=t,actual_kwh=v,pred_kwh=q) for t,v,q in zip(d.target_hour.iloc[va],y[va],p))
    for f,(end,stop) in enumerate(FOLDS,1):
        tr=np.arange(end); va=np.arange(end,stop)
        for name,col in [('Persistence','y_lag_1h'),('Yesterday','y_lag_24h'),('LastWeek','y_lag_168h')]:
            record(name,f,tr,va,d[col].to_numpy()[va])
        for name,(est,grid) in specs().items():
            features=GROUPS['AB']; X=d[features]; p=pipe(est)
            if grid:
                p=GridSearchCV(p,{f'{est.__class__.__name__.lower()}__{k}':v for k,v in grid.items()},scoring='neg_mean_absolute_error',cv=TimeSeriesSplit(n_splits=3),n_jobs=1,error_score='raise')
            start=time.perf_counter(); p.fit(X.iloc[tr],y[tr]); fit=time.perf_counter()-start
            start=time.perf_counter(); pv=p.predict(X.iloc[va]); infer=time.perf_counter()-start
            record(name,f,tr,va,pv,mean_absolute_error(y[tr],p.predict(X.iloc[tr])),fit,infer)
            params.append(dict(model=name,fold=f,parameters=json.dumps(getattr(p,'best_params_',{}),sort_keys=True)))
        for group,features in GROUPS.items():
            X=d[features]; p=locked_svr().fit(X.iloc[tr],y[tr]); pv=p.predict(X.iloc[va]); name='LockedSVR_'+group
            record(name,f,tr,va,pv,mean_absolute_error(y[tr],p.predict(X.iloc[tr])))
            ablation.append(dict(fold=f,group=group,features=len(features),**metrics(y[va],pv)))
        X=d[GROUPS['AB']]
        for frac in [.25,.5,.75,1.]:
            take=max(24,int(end*frac)); rows=tr[-take:]
            for name,p in [('SVR',locked_svr()),('RandomForest',pipe(RandomForestRegressor(n_estimators=80,max_depth=8,random_state=SEED,n_jobs=1)))]:
                p.fit(X.iloc[rows],y[rows]); curves.append(dict(model=name,fold=f,fraction=frac,n_train=take,train_mae=mean_absolute_error(y[rows],p.predict(X.iloc[rows])),validation_mae=mean_absolute_error(y[va],p.predict(X.iloc[va]))))
        for c in [.1,1,10]:
            for eps in [.01,.05,.1]:
                p=pipe(SVR(C=c,epsilon=eps,gamma='scale')).fit(X.iloc[tr],y[tr])
                sensitivity.append(dict(fold=f,C=c,epsilon=eps,**metrics(y[va],p.predict(X.iloc[va]))))
        print('completed fold',f,flush=True)
    pr=pd.DataFrame(pred); sc=pd.DataFrame(scores); pr.to_csv(out/'predictions.csv',index=False);sc.to_csv(out/'fold_metrics.csv',index=False)
    pd.DataFrame(params).to_csv(out/'nested_parameters.csv',index=False)
    summary=sc.groupby('model',as_index=False).agg(mae=('mae','mean'),mae_sd=('mae','std'),rmse=('rmse','mean'),r2=('r2','mean'),train_mae=('train_mae','mean'),fit_s=('fit_s','mean'),pred_s=('pred_s','mean')).sort_values('mae')
    summary.to_csv(out/'model_comparison.csv',index=False)
    lc=pd.DataFrame(curves); lc.to_csv(out/'learning_curves.csv',index=False)
    sens=pd.DataFrame(sensitivity);sens.to_csv(out/'sensitivity.csv',index=False)
    ab=pd.DataFrame(ablation);ab.to_csv(out/'ablation.csv',index=False)
    wide=pr.pivot(index=['fold','target_hour','actual_kwh'],columns='model',values='pred_kwh').reset_index()
    assert len(wide)==1872 and wide.notna().all().all()
    actual=wide.actual_kwh.to_numpy(); folds=wide.fold.to_numpy(); ref=wide.LockedSVR_AB.to_numpy(); ref_loss=np.abs(actual-ref)
    comparisons=['Persistence','Yesterday','LastWeek','RandomForest','LockedSVR_A','LockedSVR_ABC','LockedSVR_ABCD']
    tests=[]
    for name in comparisons:
        loss=np.abs(actual-wide[name].to_numpy()); diff=loss-ref_loss; stat,p=dm_hac(diff,24)
        lo,hi=block_ci(diff,folds,24); lo48,hi48=block_ci(diff,folds,48)
        tests.append(dict(comparator=name,n=len(diff),reference_mae=ref_loss.mean(),comparator_mae=loss.mean(),mae_gain=diff.mean(),gain_pct=100*diff.mean()/loss.mean(),dm_hac24=stat,p_raw=p,p_hac48=dm_hac(diff,48)[1],ci24_low=lo,ci24_high=hi,ci48_low=lo48,ci48_high=hi48))
    h=pd.DataFrame(tests);h['p_holm']=holm(h.p_raw);h['p_holm_hac48']=holm(h.p_hac48);h['reject_005']=h.p_holm<.05;h.to_csv(out/'hypothesis_tests.csv',index=False)
    residual=actual-ref; rt=pd.DataFrame(dict(fold=folds,target_hour=wide.target_hour,actual=actual,prediction=ref,residual=residual));rt.to_csv(out/'residuals.csv',index=False)
    pd.DataFrame({'lag':np.arange(49),'acf':acf(residual,48)}).to_csv(out/'residual_acf.csv',index=False)
    pd.DataFrame([dict(mean_residual=residual.mean(),std=residual.std(ddof=1),mae=ref_loss.mean(),q05=np.quantile(residual,.05),q95=np.quantile(residual,.95),acf1=acf(residual,48)[1],acf24=acf(residual,48)[24])]).to_csv(out/'residual_summary.csv',index=False)
    # Charts are built only from measured outputs.
    plt.style.use('seaborn-v0_8-whitegrid'); blue='#22577A'; teal='#168C80'; orange='#D97706'
    def save(fig,name):
        fig.tight_layout();fig.savefig(out/name,dpi=200,bbox_inches='tight');plt.close(fig)
    comp=summary[~summary.model.str.startswith('LockedSVR')].sort_values('mae',ascending=False)
    fig,ax=plt.subplots(figsize=(10,6));ax.barh(comp.model,comp.mae,xerr=comp.mae_sd,color=[orange if m in ['Persistence','Yesterday','LastWeek'] else blue for m in comp.model],capsize=3);ax.set(xlabel='Mean outer-fold MAE (kWh), ± fold SD',title='10 regression algorithms + three naive baselines');save(fig,'model_comparison.png')
    fig,ax=plt.subplots(figsize=(9,5)); z=h.iloc[::-1]; ax.errorbar(z.mae_gain,z.comparator,xerr=[z.mae_gain-z.ci24_low,z.ci24_high-z.mae_gain],fmt='o',color=teal,capsize=4);ax.axvline(0,color='black',ls='--');ax.set(xlabel='Comparator MAE − locked SVR AB MAE (kWh)',title='Paired development loss differences · 95% block-bootstrap intervals');save(fig,'hypotheses.png')
    fig,axs=plt.subplots(1,2,figsize=(11,4.5),sharey=True)
    for ax,(name,sub) in zip(axs,lc.groupby('model')):
        g=sub.groupby('fraction').mean(numeric_only=True);ax.plot(g.index*100,g.train_mae,'o-',color=blue,label='Training');ax.plot(g.index*100,g.validation_mae,'o-',color=orange,label='Validation');ax.set(title=name,xlabel='Most recent fraction of outer training data (%)');ax.legend()
    axs[0].set_ylabel('MAE (kWh)');save(fig,'learning_curves.png')
    fig,axs=plt.subplots(2,2,figsize=(11,7));axs[0,0].hist(residual,bins=35,color=blue);axs[0,0].set(title='Residual distribution',xlabel='Actual − forecast (kWh)');axs[0,1].scatter(ref,residual,s=8,alpha=.3,color=teal);axs[0,1].axhline(0,color='black');axs[0,1].set(title='Residual vs predicted',xlabel='Predicted kWh',ylabel='Residual kWh');axs[1,0].stem(np.arange(49),acf(residual,48));axs[1,0].set(title='Residual autocorrelation',xlabel='Lag (hours)');axs[1,1].plot(actual[:168],label='Actual',color=blue);axs[1,1].plot(ref[:168],label='Forecast',color=orange);axs[1,1].set(title='First validation week',xlabel='Hour',ylabel='kWh');axs[1,1].legend();save(fig,'residuals.png')
    fig,ax=plt.subplots(figsize=(7.5,4.5));g=ab.groupby('group').agg(mae=('mae','mean'),sd=('mae','std'),features=('features','first')).reindex(GROUPS);ax.bar([f'{i} ({v})' for i,v in zip(g.index,g.features)],g.mae,yerr=g.sd,color=[blue,teal,blue,blue],capsize=4);ax.set(xlabel='Feature group (feature count)',ylabel='Mean fold MAE (kWh)',title='Locked SVR feature ablation');save(fig,'ablation.png')
    fig,ax=plt.subplots(figsize=(7,4.5));matrix=sens.groupby(['C','epsilon']).mae.mean().unstack();im=ax.imshow(matrix,cmap='YlGnBu_r');ax.set_xticks(range(len(matrix.columns)),matrix.columns);ax.set_yticks(range(len(matrix.index)),matrix.index);ax.set(xlabel='epsilon',ylabel='C',title='SVR sensitivity (development MAE, kWh)')
    for i in range(len(matrix.index)):
      for j in range(len(matrix.columns)):ax.text(j,i,f'{matrix.iloc[i,j]:.3f}',ha='center',va='center',color='black',bbox=dict(facecolor='white',alpha=.7,edgecolor='none'))
    fig.colorbar(im,ax=ax);save(fig,'sensitivity.png')
    provenance=dict(source='SmartWatt part-3-evaluation 19c4f02; hourly_features.csv first 2497 rows',development_rows=len(d),first=d.target_hour.iloc[0],last=d.target_hour.iloc[-1],dev_canonical_csv_sha256=hashlib.sha256(d.to_csv(index=False).encode()).hexdigest(),folds=FOLDS,python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,scipy=scipy.__version__,seed=SEED,holdout_rows_read=0,interpretation='retrospective exploratory only; no model or final holdout change')
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2))
    print(summary.to_string(index=False)); print(h.to_string(index=False))
if __name__=='__main__':main()
