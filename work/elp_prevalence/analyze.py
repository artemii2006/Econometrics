"""Independent prevalence norms joined to ELP: matched-sample OLS comparison."""
from pathlib import Path
import json,hashlib,os
R=Path(__file__).resolve().parents[2];O=R/'outputs/elp_prevalence';O.mkdir(exist_ok=True,parents=True)
import numpy as np,pandas as pd,statsmodels.api as sm,statsmodels.formula.api as sf
from scipy.stats import norm
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score,mean_absolute_error

rawnorm=pd.read_excel(R/'work/elp_prevalence/ESM2.xlsx',sheet_name='Prevalence',keep_default_na=False)
country=pd.read_excel(R/'work/elp_prevalence/ESM2.xlsx',sheet_name='UK vs US',keep_default_na=False)
for v in [rawnorm,country]:v['key']=v.Word.str.strip().str.casefold()
bad=set(rawnorm.loc[rawnorm.key.duplicated(keep=False),'key'])
norms=rawnorm[~rawnorm.key.isin(bad)].copy()
country=country[~country.key.isin(bad)].copy()
norms=norms.merge(country[['key','Prevalence_UK','Prevalence_US']],on='key',validate='one_to_one')
assert np.max(abs(norms.Prevalence-norm.ppf(.005+.99*norms.Pknown)))<1e-10
norms=norms.rename(columns={'Word':'Word_norm','Prevalence':'prev','Prevalence_US':'prev_us','Prevalence_UK':'prev_uk'})
# Only independent word knowledge columns are merged. ELP-derived accuracy / RT
# from ESM1 are explicitly not used as predictors or prevalence estimates.
cols=['key','Word_norm','Pknown','Nobs','prev','prev_us','prev_uk']
d0=pd.read_csv(R/'outputs/elp_residual_audit/word_sample.csv',keep_default_na=False,low_memory=False)
for c in d0.columns:
    if c not in ['Word','POS','family','split','frequency_band','pos_group']:d0[c]=pd.to_numeric(d0[c],errors='coerce')
d0['key']=d0.Word.str.strip().str.casefold();d0['original_wi']=np.arange(len(d0))
joined=d0.merge(norms[cols],on='key',how='left',validate='one_to_one')
joined[['Word','Word_norm','original_wi','prev','Pknown','Nobs']].to_csv(O/'merge_audit.csv',index=False)
d=joined.dropna(subset=['prev']).reset_index(drop=True)
d.to_csv(O/'word_sample.csv',index=False)
audit={'source_article':'https://doi.org/10.3758/s13428-018-1077-9',
 'norms_download':'https://static-content.springer.com/esm/art%3A10.3758%2Fs13428-018-1077-9/MediaObjects/13428_2018_1077_MOESM2_ESM.xlsx',
 'norms_sha256':hashlib.sha256((R/'work/elp_prevalence/ESM2.xlsx').read_bytes()).hexdigest(),
 'published_n_words':61858,'downloaded_rows':len(rawnorm),'excluded_ambiguous_casefold_keys':sorted(bad),
 'original_elp_n':len(d0),'exact_matched_n':len(d),'unmatched_n':int(joined.prev.isna().sum()),
 'match_rule':'Whitespace trim and Unicode casefold; ambiguous keys excluded; no stemming, lemmatization or imputation.',
 'scale':'prev = normal quantile(0.005 + 0.99*Pknown); an independent estimate, not ELP accuracy.',
 'excluded_external_columns':['I_Mean_RT','I_Zscore','I_Mean_Accuracy','Prev_ELP_LDT'],
 'coverage_fraction':len(d)/len(d0),'prevalence_summary':d.prev.describe().to_dict(),
 'nobs_summary':d.Nobs.describe().to_dict()}
(O/'data_audit.json').write_text(json.dumps(audit,indent=2))
base=json.load(open(R/'outputs/elp_residual_audit/recommended_model.json'))['formula']
P='bs(prev,knots=(1,2),lower_bound=-2.6,upper_bound=2.6)'
forms={'matched_baseline':base,'prevalence_linear':base+'+prev',
       'prevalence_quadratic':base+'+prev+I(prev**2)',
       'prevalence_spline':base+'+'+P,
       'prevalence_frequency':base+'+'+P+'+prev:f'}
(O/'candidate_protocol.json').write_text(json.dumps({'forms':forms,'primary_addition':'prevalence_linear','selection':'Best development family-grouped 5-fold CV R2, not RESET. Matched-sample baseline. Prior holdout already inspected. Further forms and US norms are exploratory sensitivity checks.'},indent=2))
tr=np.flatnonzero(d.split=='development');te=np.flatnonzero(d.split=='holdout');cv=list(GroupKFold(5).split(d.iloc[tr],groups=d.iloc[tr].family))
def reset(fit,groups=None):
    X=fit.model.exog;y=fit.model.endog;p=np.asarray(fit.fittedvalues);p=(p-p.mean())/p.std()
    E=np.column_stack([p**2,p**3]);E-=X@np.linalg.lstsq(X,E,rcond=None)[0];Q,_=np.linalg.qr(E)
    model=sm.OLS(y,np.column_stack([X,Q*np.sqrt(len(y))]))
    a=model.fit(cov_type='HC3') if groups is None else model.fit(cov_type='cluster',cov_kwds={'groups':groups},use_t=True)
    T=np.zeros((2,len(a.params)));T[:,-2:]=np.eye(2)
    return float(a.wald_test(T,use_f=True,scalar=True).pvalue)
rows=[];fits={};Xs={};oofs={};holdouts={}
for name,formula in forms.items():
    mod=sf.ols(formula,d);X,y=mod.exog,mod.endog
    assert np.linalg.matrix_rank(X)==X.shape[1] and np.linalg.cond(X)<1e10
    f=mod.fit(cov_type='HC3');fits[name]=f;Xs[name]=X
    pred=np.empty(len(tr));scores=[]
    for tri,vai in cv:
        b=np.linalg.lstsq(X[tr[tri]],y[tr[tri]],rcond=None)[0];pred[vai]=X[tr[vai]]@b;scores.append(r2_score(y[tr[vai]],pred[vai]))
    oofs[name]=pred
    rows.append({'model':name,'n':len(d),'parameters':X.shape[1],'cv_r2':r2_score(y[tr],pred),'cv_fold_sd':np.std(scores,ddof=1),'r2':f.rsquared,
     'interaction_coefficient':f.params['f:n'],'interaction_se_HC3':f.bse['f:n'],'interaction_p_HC3':f.pvalues['f:n'],
     'reset_2_3_HC3_p':reset(f),'reset_2_3_family_cluster_p':reset(f,d.family)})
    print(rows[-1],flush=True)
metrics=pd.DataFrame(rows);chosen=metrics.sort_values('cv_r2',ascending=False).iloc[0].model
metrics['selected_by_dev_cv']=metrics.model==chosen
for i,row in metrics.iterrows():
    name=row.model;X=Xs[name];y=fits[name].model.endog;b=np.linalg.lstsq(X[tr],y[tr],rcond=None)[0];pred=X[te]@b
    smear=np.exp(y[tr]-X[tr]@b).mean();ms=np.exp(pred)*smear;holdouts[name]=ms
    metrics.loc[i,'test_r2_log']=r2_score(y[te],pred);metrics.loc[i,'test_mae_ms']=mean_absolute_error(d.iloc[te].I_Mean_RT,ms)
metrics.to_csv(O/'model_comparison.csv',index=False)
selected={'name':chosen,'formula':forms[chosen],'n':len(d),'train_n':len(tr),'test_n':len(te),'term':'f:n'}
(O/'selected_model.json').write_text(json.dumps(selected,indent=2))
fit=fits[chosen]
(O/'selected_summary.txt').write_text(fit.summary().as_text())
pd.DataFrame({'term':fit.params.index,'coefficient':fit.params.values,'HC3_se':fit.bse.values,'p_HC3':fit.pvalues.values}).to_csv(O/'selected_coefficients.csv',index=False)
for name in set(['matched_baseline','prevalence_linear',chosen]):
    sub=d.iloc[tr].copy();sub['oof_pred']=oofs[name];sub['oof_resid']=sub.y-sub.oof_pred;sub.to_csv(O/f'oof_{name}.csv',index=False)
pd.DataFrame({'Word':d.iloc[te].Word,'observed_ms':d.iloc[te].I_Mean_RT,'predicted_ms':holdouts[chosen]}).to_csv(O/'holdout_predictions.csv',index=False)
# Same external collection restricted to US respondents: a regional sensitivity.
us=[]
for name in ['prevalence_linear',chosen]:
    sub=d.copy();sub['prev']=sub.prev_us
    f=sf.ols(forms[name],sub).fit(cov_type='HC3')
    us.append({'model':name,'n':len(sub),'interaction_coefficient':f.params['f:n'],'interaction_p_HC3':f.pvalues['f:n'],'reset_2_3_HC3_p':reset(f)})
pd.DataFrame(us).to_csv(O/'US_norms_sensitivity.csv',index=False)
print('SELECTED',chosen,flush=True);print(metrics.to_string(index=False),flush=True);print('US',us,flush=True)
