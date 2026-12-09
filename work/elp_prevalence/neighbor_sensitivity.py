"""Exploratory check of knownness as a moderator of the neighbor association."""
from pathlib import Path
import json
import numpy as np,pandas as pd,statsmodels.api as sm,statsmodels.formula.api as sf
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score,mean_absolute_error
R=Path(__file__).resolve().parents[2];O=R/'outputs/elp_prevalence'
d=pd.read_csv(O/'word_sample.csv',keep_default_na=False,low_memory=False)
for c in d.columns:
    if c not in ['Word','Word_norm','key','POS','pos_group','family','split','frequency_band']:d[c]=pd.to_numeric(d[c],errors='coerce')
s=json.load(open(O/'selected_model.json'));formula=s['formula']+'+prev:n';f=sf.ols(formula,d).fit(cov_type='HC3')
X,y=f.model.exog,f.model.endog
assert np.linalg.matrix_rank(X)==X.shape[1]
tr=np.flatnonzero(d.split=='development');te=np.flatnonzero(d.split=='holdout');p=np.empty(len(tr))
for a,b in GroupKFold(5).split(d.iloc[tr],groups=d.iloc[tr].family):
    coef=np.linalg.lstsq(X[tr[a]],y[tr[a]],rcond=None)[0];p[b]=X[tr[b]]@coef
b=np.linalg.lstsq(X[tr],y[tr],rcond=None)[0];pred=X[te]@b;smear=np.exp(y[tr]-X[tr]@b).mean()
q=np.asarray(f.fittedvalues);q=(q-q.mean())/q.std();E=np.column_stack([q**2,q**3]);E-=X@np.linalg.lstsq(X,E,rcond=None)[0];Q,_=np.linalg.qr(E)
aug=sm.OLS(y,np.column_stack([X,Q*np.sqrt(len(y))])).fit(cov_type='HC3');T=np.zeros((2,len(aug.params)));T[:,-2:]=np.eye(2)
r={'formula':formula,'n':len(d),'r2':f.rsquared,'cv_r2':r2_score(y[tr],p),'test_r2_log':r2_score(y[te],pred),'test_mae_ms':mean_absolute_error(np.exp(y[te]),np.exp(pred)*smear),
 'frequency_neighbors_coefficient':f.params['f:n'],'frequency_neighbors_se':f.bse['f:n'],'frequency_neighbors_p':f.pvalues['f:n'],
 'frequency_neighbors_ci_low':f.conf_int().loc['f:n',0],'frequency_neighbors_ci_high':f.conf_int().loc['f:n',1],
 'prevalence_neighbors_coefficient':f.params['prev:n'],'prevalence_neighbors_se':f.bse['prev:n'],'prevalence_neighbors_p':f.pvalues['prev:n'],
 'reset_2_3_HC3_p':float(aug.wald_test(T,use_f=True,scalar=True).pvalue),
 'note':'Exploratory additional check proposed after fitting additive prevalence controls; not a preregistered confirmation. Does frequency-neighbor interaction survive allowing independent knownness to modify the neighbor association?'}
(O/'knownness_neighbor_sensitivity.json').write_text(json.dumps(r,indent=2))
(O/'neighbor_sensitivity_model.json').write_text(json.dumps({'name':'knownness_neighbor_sensitivity','formula':formula,'term':'f:n'},indent=2))
print(json.dumps(r,indent=2),flush=True)
