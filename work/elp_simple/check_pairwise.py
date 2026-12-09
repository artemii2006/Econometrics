"""Two targeted compact sensitivities retaining controls from the rich model."""
from pathlib import Path
import json
import numpy as np,pandas as pd,statsmodels.api as sm,statsmodels.formula.api as sf
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score,mean_absolute_error
R=Path(__file__).resolve().parents[2];O=R/'outputs/elp_simple'
d=pd.read_csv(O/'word_sample.csv',keep_default_na=False,low_memory=False)
for c in d.columns:
    if c not in ['Word','Word_norm','key','POS','pos_group','family','split','frequency_band']:d[c]=pd.to_numeric(d[c],errors='coerce')
base=json.load(open(O/'candidate_protocol.json'))['forms']['quadratic_14']
forms={'pairwise_16':base+'+f:l+f:aoa','pairwise_distance_17':base+'+f:l+f:aoa+I(dist**2)'}
(O/'targeted_sensitivity_protocol.json').write_text(json.dumps({'forms':forms,'reason':'Compact hypothesis coefficients change with specification; retain frequency-length and frequency-AoA controls present in the rich model, and curvature in OLD20 supported by the prior residual audit. Added after initial compact results; exploratory. Same development CV, no p-value selection.'},indent=2))
tr=np.flatnonzero(d.split=='development');te=np.flatnonzero(d.split=='holdout');cv=list(GroupKFold(5).split(d.iloc[tr],groups=d.iloc[tr].family))
def reset(fit,groups=None):
    X=fit.model.exog;y=fit.model.endog;p=np.asarray(fit.fittedvalues);p=(p-p.mean())/p.std();E=np.column_stack([p**2,p**3]);E-=X@np.linalg.lstsq(X,E,rcond=None)[0];Q,_=np.linalg.qr(E)
    model=sm.OLS(y,np.column_stack([X,Q*np.sqrt(len(y))]));a=model.fit(cov_type='HC3') if groups is None else model.fit(cov_type='cluster',cov_kwds={'groups':groups},use_t=True)
    T=np.zeros((2,len(a.params)));T[:,-2:]=np.eye(2);return float(a.wald_test(T,use_f=True,scalar=True).pvalue)
rows=[]
for name,formula in forms.items():
    fit=sf.ols(formula,d).fit(cov_type='HC3');X,y=fit.model.exog,fit.model.endog;assert np.linalg.matrix_rank(X)==X.shape[1]
    p=np.empty(len(tr));scores=[]
    for tri,vai in cv:
        b=np.linalg.lstsq(X[tr[tri]],y[tr[tri]],rcond=None)[0];p[vai]=X[tr[vai]]@b;scores.append(r2_score(y[tr[vai]],p[vai]))
    b=np.linalg.lstsq(X[tr],y[tr],rcond=None)[0];pred=X[te]@b;smear=np.exp(y[tr]-X[tr]@b).mean()
    row={'model':name,'parameters':X.shape[1],'n':len(d),'r2':fit.rsquared,'cv_r2':r2_score(y[tr],p),'cv_fold_sd':np.std(scores,ddof=1),'test_r2_log':r2_score(y[te],pred),'test_mae_ms':mean_absolute_error(np.exp(y[te]),np.exp(pred)*smear),'reset_2_3_HC3_p':reset(fit),'reset_2_3_family_p':reset(fit,d.family),'frequency_neighbor_coefficient':fit.params['f:n'],'frequency_neighbor_se_HC3':fit.bse['f:n'],'frequency_neighbor_p_HC3':fit.pvalues['f:n'],'knownness_neighbor_coefficient':fit.params['p:n'],'knownness_neighbor_se_HC3':fit.bse['p:n'],'knownness_neighbor_p_HC3':fit.pvalues['p:n'],'condition_number':np.linalg.cond(X)}
    rows.append(row)
    pd.DataFrame({'term':fit.params.index,'coefficient':fit.params.values,'HC3_se':fit.bse.values,'p_HC3':fit.pvalues.values,'ci_low':fit.conf_int()[0].values,'ci_high':fit.conf_int()[1].values}).to_csv(O/f'coefficients_{name}.csv',index=False)
    sub=d.iloc[tr].copy();sub['oof_pred']=p;sub['oof_resid']=sub.y-sub.oof_pred;sub.to_csv(O/f'oof_{name}.csv',index=False)
    print(row,flush=True)
pd.DataFrame(rows).to_csv(O/'targeted_sensitivity_comparison.csv',index=False)
