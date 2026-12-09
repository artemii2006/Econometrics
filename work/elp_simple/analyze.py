"""Compact ELP OLS models with matched words, unchanged splits and no splines."""
from pathlib import Path
import json,os,importlib.metadata as md
R=Path(__file__).resolve().parents[2];O=R/'outputs/elp_simple';O.mkdir(exist_ok=True,parents=True)
import numpy as np,pandas as pd,statsmodels.api as sm,statsmodels.formula.api as sf
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score,mean_absolute_error
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan
from patsy import build_design_matrices
d=pd.read_csv(R/'outputs/elp_prevalence/word_sample.csv',keep_default_na=False,low_memory=False)
for col in d.columns:
    if col not in ['Word','Word_norm','key','POS','pos_group','family','split','frequency_band']:d[col]=pd.to_numeric(d[col],errors='coerce')
d['p']=d.prev-2;d['dist']=d.OLD-3;d['g']=np.log1p(d.Ortho_N)
assert len(d)==22789 and d.Word.nunique()==len(d)
core='f+l+aoa+p+n'
controls=core+'+dist+cd'
forms={
 'core_8': 'y ~ '+core+'+f:n+p:n',
 'frequency_only_interaction_9':'y ~ '+controls+'+f:n',
 'both_interactions_10':'y ~ '+controls+'+f:n+p:n',
 'quadratic_14':'y ~ '+controls+'+f:n+p:n+I(f**2)+I(l**2)+I(aoa**2)+I(p**2)',
 'cubic_knownness_15':'y ~ '+controls+'+f:n+p:n+I(f**2)+I(l**2)+I(aoa**2)+I(p**2)+I(p**3)',
 'log_neighbors_15':'y ~ f+l+aoa+p+g+dist+cd+f:g+p:g+I(f**2)+I(l**2)+I(aoa**2)+I(p**2)+I(p**3)',
}
policy={'forms':forms,'selection':'Among raw-neighbor models containing BOTH interactions, choose fewest coefficients with development group CV R2 no more than 0.005 below best eligible compact model. No selection by p-values or holdout. Log-neighbor model is a separate shape sensitivity.','eligible':['core_8','both_interactions_10','quadratic_14','cubic_knownness_15'],'counts_include_intercept':True,'reference_96_model':'Previous exploratory model, reported as benchmark, not refitted.','data':'Same 22,789 words and old family-grouped development/holdout labels. All new comparisons exploratory; holdout has been inspected before.'}
(O/'candidate_protocol.json').write_text(json.dumps(policy,indent=2))
d.to_csv(O/'word_sample.csv',index=False)
tr=np.flatnonzero(d.split=='development');te=np.flatnonzero(d.split=='holdout');cv=list(GroupKFold(5).split(d.iloc[tr],groups=d.iloc[tr].family))
def reset(fit,groups=None):
    X=fit.model.exog;y=fit.model.endog;p=np.asarray(fit.fittedvalues);p=(p-p.mean())/p.std()
    E=np.column_stack([p**2,p**3]);E-=X@np.linalg.lstsq(X,E,rcond=None)[0];Q,_=np.linalg.qr(E)
    model=sm.OLS(y,np.column_stack([X,Q*np.sqrt(len(y))]))
    a=model.fit(cov_type='HC3') if groups is None else model.fit(cov_type='cluster',cov_kwds={'groups':groups},use_t=True)
    T=np.zeros((2,len(a.params)));T[:,-2:]=np.eye(2)
    return float(a.wald_test(T,use_f=True,scalar=True).pvalue)
fits={};Xs={};oofs={};holdouts={};rows=[]
for name,formula in forms.items():
    mod=sf.ols(formula,d);X,y=mod.exog,mod.endog
    assert np.linalg.matrix_rank(X)==X.shape[1] and np.linalg.cond(X)<1e8
    f=mod.fit(cov_type='HC3');fits[name]=f;Xs[name]=X
    pf=np.empty(len(tr));scores=[]
    for tri,vai in cv:
        b=np.linalg.lstsq(X[tr[tri]],y[tr[tri]],rcond=None)[0]
        pf[vai]=X[tr[vai]]@b;scores.append(r2_score(y[tr[vai]],pf[vai]))
    oofs[name]=pf
    ft='f:g' if 'log_neighbors' in name else 'f:n';pt='p:g' if 'log_neighbors' in name else 'p:n'
    row={'model':name,'parameters':X.shape[1],'n':len(d),'r2':f.rsquared,'adj_r2':f.rsquared_adj,
         'cv_r2':r2_score(y[tr],pf),'cv_fold_sd':np.std(scores,ddof=1),'condition_number':np.linalg.cond(X),
         'frequency_neighbor_coefficient':f.params[ft],'frequency_neighbor_se_HC3':f.bse[ft],'frequency_neighbor_p_HC3':f.pvalues[ft],
         'reset_2_3_HC3_p':reset(f),'reset_2_3_family_p':reset(f,d.family),
         'bp_koenker_p':het_breuschpagan(f.resid,X)[1]}
    if pt in f.params:
        row.update(knownness_neighbor_coefficient=f.params[pt],knownness_neighbor_se_HC3=f.bse[pt],knownness_neighbor_p_HC3=f.pvalues[pt])
    rows.append(row)
    pd.DataFrame({'term':f.params.index,'coefficient':f.params.values,'HC3_se':f.bse.values,'p_HC3':f.pvalues.values,'ci_low':f.conf_int()[0].values,'ci_high':f.conf_int()[1].values}).to_csv(O/f'coefficients_{name}.csv',index=False)
    (O/f'summary_{name}.txt').write_text(f.summary().as_text())
    print(row,flush=True)
m=pd.DataFrame(rows);eligible=m[m.model.isin(policy['eligible'])];best=float(eligible.cv_r2.max())
chosen=eligible[eligible.cv_r2>=best-.005].sort_values(['parameters','cv_r2'],ascending=[True,False]).iloc[0].model
m['recommended']=m.model==chosen
for i,row in m.iterrows():
    name=row.model;X=Xs[name];y=fits[name].model.endog;b=np.linalg.lstsq(X[tr],y[tr],rcond=None)[0];pred=X[te]@b
    smear=np.exp(y[tr]-X[tr]@b).mean();ms=np.exp(pred)*smear;holdouts[name]=ms
    m.loc[i,'test_r2_log']=r2_score(y[te],pred);m.loc[i,'test_mae_ms']=mean_absolute_error(np.exp(y[te]),ms)
m.to_csv(O/'compact_model_comparison.csv',index=False)
ref=json.load(open(R/'outputs/elp_prevalence/knownness_neighbor_sensitivity.json'))
(O/'reference_96_model.json').write_text(json.dumps(ref,indent=2))
selected={'name':chosen,'formula':forms[chosen],'n':len(d),'train_n':len(tr),'test_n':len(te),'term':'f:n','moderator_term':'p:n','parameters':int(m.set_index('model').loc[chosen,'parameters']),'selection_rule':policy['selection']}
(O/'selected_model.json').write_text(json.dumps(selected,indent=2))
pd.DataFrame({'Word':d.iloc[te].Word,'observed_ms':d.iloc[te].I_Mean_RT,'predicted_ms':holdouts[chosen]}).to_csv(O/'holdout_predictions.csv',index=False)
for name in set(['core_8','cubic_knownness_15',chosen]):
    sub=d.iloc[tr].copy();sub['oof_pred']=oofs[name];sub['oof_resid']=sub.y-sub.oof_pred;sub.to_csv(O/f'oof_{name}.csv',index=False)
f=fits[chosen];X=f.model.exog
pd.DataFrame({'term':f.params.index,'VIF':[variance_inflation_factor(X,i) for i in range(X.shape[1])]}).to_csv(O/'selected_vif.csv',index=False)
sens=[]
for name in [chosen,'cubic_knownness_15']:
    sub=d.copy();sub['p']=sub.prev_us-2
    fit=sf.ols(forms[name],sub).fit(cov_type='HC3')
    sens.append({'model':name,'frequency_neighbor_coefficient':fit.params['f:n'],'frequency_neighbor_p_HC3':fit.pvalues['f:n'],'knownness_neighbor_coefficient':fit.params['p:n'],'knownness_neighbor_p_HC3':fit.pvalues['p:n'],'reset_p':reset(fit)})
pd.DataFrame(sens).drop_duplicates('model').to_csv(O/'US_norms_sensitivity.csv',index=False)
print('RECOMMENDED',chosen,flush=True);print(m.to_string(index=False),flush=True)
