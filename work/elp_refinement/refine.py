from pathlib import Path
import json,os
ROOT=Path(__file__).resolve().parents[2];O=ROOT/'outputs/elp_refinement';O.mkdir(exist_ok=True,parents=True)
import numpy as np,pandas as pd,statsmodels.api as sm,statsmodels.formula.api as sf
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score,mean_absolute_error
from patsy import build_design_matrices

raw=pd.read_csv(ROOT/'outputs/elp_regression/analysis_sample.csv',keep_default_na=False,low_memory=False)
for c in raw.columns:
    if c not in ['Word','POS','family','split','frequency_band']:raw[c]=pd.to_numeric(raw[c],errors='coerce')
d=raw.dropna(subset=['aoa','NSyll','NMorph']).reset_index(drop=True)
tr=np.flatnonzero(d.split=='development');te=np.flatnonzero(d.split=='holdout')
F='bs(f,df=4)';L='bs(Length,df=4)';A='bs(aoa,df=4)';N='bs(n,knots=(1,),lower_bound=0,upper_bound=5)'
base=f'{F}*{L}+{N}+NSyll+NMorph'
forms={
 'previous':f'y ~ {base}+aoa+I(aoa**2)+f:n',
 'nonlinear_aoa':f'y ~ {base}+{A}+f:n',
 'aoa_frequency':f'y ~ {base}+{F}*{A}+f:n',
 'aoa_frequency_length':f'y ~ {base}+{F}*{A}+{A}:{L}+f:n',
 'aoa_frequency_log_neighbors':f'y ~ {base}+{F}*{A}+f:logn',
}
(O/'candidate_protocol.json').write_text(json.dumps({'selection':'Highest development 5-fold group CV R2, not RESET p-value. Old holdout already inspected in prior analysis, so reused holdout is not an independent confirmation.','forms':forms,'n':len(d)},indent=2))
cv=list(GroupKFold(5).split(d.iloc[tr],groups=d.iloc[tr].family))
def reset(fit,groups=None):
    X=fit.model.exog;y=fit.model.endog
    p=np.asarray(fit.fittedvalues);p=(p-p.mean())/p.std()
    E=np.column_stack([p**2,p**3]);E-=X@np.linalg.lstsq(X,E,rcond=None)[0]
    Q,R=np.linalg.qr(E);Z=Q*np.sqrt(len(X));aug=sm.OLS(y,np.column_stack([X,Z]))
    a=aug.fit(cov_type='HC3') if groups is None else aug.fit(cov_type='cluster',cov_kwds={'groups':groups},use_t=True)
    R=np.zeros((2,len(a.params)));R[:,-2:]=np.eye(2)
    return float(a.wald_test(R,use_f=True,scalar=True).pvalue)
rows=[];fits={};designs={}
for name,formula in forms.items():
    mod=sf.ols(formula,d);X,y=mod.exog,mod.endog
    assert np.linalg.matrix_rank(X)==X.shape[1] and np.linalg.cond(X)<1e10
    fit=mod.fit(cov_type='HC3');fits[name]=fit;designs[name]=X
    pred=np.empty(len(tr));scores=[]
    for tri,vai in cv:
        b=np.linalg.lstsq(X[tr[tri]],y[tr[tri]],rcond=None)[0]
        pred[vai]=X[tr[vai]]@b;scores.append(r2_score(y[tr[vai]],pred[vai]))
    term='f:logn' if 'log_neighbors' in name else 'f:n'
    rows.append({'model':name,'n':len(d),'p':X.shape[1],'cv_r2':r2_score(y[tr],pred),'cv_fold_sd':np.std(scores,ddof=1),
        'coefficient':fit.params[term],'se_HC3':fit.bse[term],'p_HC3':fit.pvalues[term],'reset_2_3_p':reset(fit)})
    print(name,rows[-1],flush=True)
metrics=pd.DataFrame(rows);chosen=metrics.sort_values('cv_r2',ascending=False).iloc[0].model
metrics['selected_by_dev_cv']=metrics.model==chosen
for i,row in metrics.iterrows():
    name=row.model;X=designs[name];y=fits[name].model.endog
    b=np.linalg.lstsq(X[tr],y[tr],rcond=None)[0];pred=X[te]@b
    smear=np.exp(y[tr]-X[tr]@b).mean()
    metrics.loc[i,'test_r2_log']=r2_score(y[te],pred)
    metrics.loc[i,'test_mae_ms']=mean_absolute_error(np.exp(y[te]),np.exp(pred)*smear)
    metrics.loc[i,'r2']=fits[name].rsquared
metrics.to_csv(O/'specification_comparison.csv',index=False)
fit=fits[chosen]
pd.DataFrame({'term':fit.params.index,'coefficient':fit.params.values,'HC3_se':fit.bse.values,'p_HC3':fit.pvalues.values}).to_csv(O/'selected_coefficients.csv',index=False)
(O/'selected_summary.txt').write_text(fit.summary().as_text());d.to_csv(O/'word_sample.csv',index=False)
effects=[]
for name in ['previous',chosen]:
    f=fits[name]
    def vec(freq,n):
        r=pd.DataFrame({'f':[np.log10(freq)],'Length':[5],'n':[n/5],'logn':[np.log1p(n)],'aoa':[0],'NSyll':[2],'NMorph':[1]})
        return np.asarray(build_design_matrices([f.model.data.design_info],r)[0])[0]
    for freq in [.1,1,10,100]:
        C=vec(freq,5)-vec(freq,0);b=float(C@f.params);se=np.sqrt(C@f.cov_params()@C)
        effects.append({'model':name,'frequency':freq,'percent':100*np.expm1(b),'ci_low':100*np.expm1(b-1.96*se),'ci_high':100*np.expm1(b+1.96*se)})
pd.DataFrame(effects).to_csv(O/'conditional_neighbor_contrasts.csv',index=False)
(O/'selected_model.json').write_text(json.dumps({'name':chosen,'formula':forms[chosen],'n':len(d),'train_n':len(tr),'test_n':len(te),'term':'f:logn' if 'log_neighbors' in chosen else 'f:n'},indent=2))
print('SELECTED',chosen,flush=True);print(metrics.to_string(index=False),flush=True)
