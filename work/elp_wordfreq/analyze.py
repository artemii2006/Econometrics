"""Controlled replacement of SUBTLEX frequency with wordfreq, no model tuning."""
from pathlib import Path
import sys,os,json,hashlib,importlib.metadata as md
R=Path(__file__).resolve().parents[2];O=R/'outputs/elp_wordfreq';O.mkdir(exist_ok=True,parents=True)
vendor=R/'work/elp_wordfreq/vendor'
if vendor.exists():sys.path.insert(0,str(vendor))
import wordfreq
import numpy as np,pandas as pd,statsmodels.api as sm,statsmodels.formula.api as sf
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score,mean_absolute_error
from statsmodels.stats.outliers_influence import variance_inflation_factor

raw=pd.read_csv(R/'outputs/elp_simple/word_sample.csv',keep_default_na=False,low_memory=False)
for c in raw.columns:
    if c not in ['Word','Word_norm','key','POS','pos_group','family','split','frequency_band']:raw[c]=pd.to_numeric(raw[c],errors='coerce')
# Every input is alphabetic; use one-token lookups, no lemmatization.
assert raw.Word.str.fullmatch('[A-Za-z]+').all()
wf_dict=wordfreq.get_frequency_dict('en',wordlist='large')
raw['wordfreq_key']=raw.Word.str.casefold()
raw['wf_exact_entry']=raw.wordfreq_key.isin(wf_dict)
raw['wf_probability']=[wordfreq.word_frequency(w,'en',wordlist='large') for w in raw.Word]
raw['wf_zipf']=[wordfreq.zipf_frequency(w,'en',wordlist='large') for w in raw.Word]
raw['wf_f']=np.where(raw.wf_probability>0,raw.wf_zipf-3,np.nan)
raw['subtlex_f']=raw.f
raw[['Word','wordfreq_key','wf_exact_entry','wf_probability','wf_zipf','wf_f','subtlex_f','SUBTLWF']].to_csv(O/'frequency_lookup.csv',index=False)
# Unknown entries return zero as a sentinel; they are not zero-frequency words.
d=raw[raw.wf_exact_entry & (raw.wf_probability>0)].copy().reset_index(drop=True)
raw[~(raw.wf_exact_entry & (raw.wf_probability>0))][['Word','wf_probability','wf_zipf']].to_csv(O/'unmatched_words.csv',index=False)
audit={'wordfreq_version':md.version('wordfreq'),'input_n':len(raw),'matched_n':len(d),'excluded_n':len(raw)-len(d),
 'lookup':'wordfreq en large; alphabetic single tokens; casefold; exact entry required and probability >0.',
 'scale':'wf_f = zipf_frequency - 3 = log10(frequency per million). Same scale as log10(SUBTLWF). Zero/unknown sentinel is excluded, not treated as an observed frequency.',
 'frequency_correlation':float(d[['subtlex_f','wf_f']].corr().iloc[0,1]),
 'subtlex_frequency_cd_correlation':float(d[['subtlex_f','cd']].corr().iloc[0,1]),
 'wordfreq_frequency_cd_correlation':float(d[['wf_f','cd']].corr().iloc[0,1]),
 'sources':'https://github.com/rspeer/wordfreq ; mixed sources include SUBTLEX, so not an entirely independent corpus.',
 'input_sha256':hashlib.sha256((R/'outputs/elp_simple/word_sample.csv').read_bytes()).hexdigest()}
tr=np.flatnonzero(d.split=='development');te=np.flatnonzero(d.split=='holdout');cv=list(GroupKFold(5).split(d.iloc[tr],groups=d.iloc[tr].family))
audit.update(train_n=len(tr),test_n=len(te))
(O/'data_audit.json').write_text(json.dumps(audit,indent=2))
formula=json.load(open(R/'outputs/elp_simple/selected_model.json'))['formula']
configs={'SUBTLEX_with_CD':('subtlex_f',formula),'wordfreq_with_CD':('wf_f',formula),
         'SUBTLEX_without_CD':('subtlex_f',formula.replace('+cd','')),
         'wordfreq_without_CD':('wf_f',formula.replace('+cd',''))}
(O/'comparison_protocol.json').write_text(json.dumps({'configs':configs,'primary':'wordfreq_with_CD','design':'Same matched words, outcome, old split and CV folds; replace frequency only. No selection by p-values or predictive metrics. Removal of subtitle contextual diversity is a separate sensitivity. Old holdout already inspected; exploratory comparison.'},indent=2))
def reset(fit,groups=None):
    X=fit.model.exog;y=fit.model.endog;p=np.asarray(fit.fittedvalues);p=(p-p.mean())/p.std()
    E=np.column_stack([p**2,p**3]);E-=X@np.linalg.lstsq(X,E,rcond=None)[0];Q,_=np.linalg.qr(E)
    model=sm.OLS(y,np.column_stack([X,Q*np.sqrt(len(y))]))
    a=model.fit(cov_type='HC3') if groups is None else model.fit(cov_type='cluster',cov_kwds={'groups':groups},use_t=True)
    T=np.zeros((2,len(a.params)));T[:,-2:]=np.eye(2)
    return float(a.wald_test(T,use_f=True,scalar=True).pvalue)
rows=[]
for name,(freq,form) in configs.items():
    sub=d.copy();sub['f']=sub[freq]
    mod=sf.ols(form,sub);X,y=mod.exog,mod.endog
    assert np.linalg.matrix_rank(X)==X.shape[1]
    fit=mod.fit(cov_type='HC3');oof=np.empty(len(tr));scores=[]
    for tri,vai in cv:
        b=np.linalg.lstsq(X[tr[tri]],y[tr[tri]],rcond=None)[0];oof[vai]=X[tr[vai]]@b;scores.append(r2_score(y[tr[vai]],oof[vai]))
    b=np.linalg.lstsq(X[tr],y[tr],rcond=None)[0];pred=X[te]@b;smear=np.exp(y[tr]-X[tr]@b).mean();ms=np.exp(pred)*smear
    row={'model':name,'parameters':X.shape[1],'n':len(sub),'r2':fit.rsquared,'cv_r2':r2_score(y[tr],oof),'cv_fold_sd':np.std(scores,ddof=1),
         'test_r2_log':r2_score(y[te],pred),'test_mae_ms':mean_absolute_error(np.exp(y[te]),ms),
         'reset_2_3_HC3_p':reset(fit),'reset_2_3_family_p':reset(fit,sub.family),
         'frequency_neighbor_coefficient':fit.params['f:n'],'frequency_neighbor_se_HC3':fit.bse['f:n'],'frequency_neighbor_p_HC3':fit.pvalues['f:n'],
         'knownness_neighbor_coefficient':fit.params['p:n'],'knownness_neighbor_se_HC3':fit.bse['p:n'],'knownness_neighbor_p_HC3':fit.pvalues['p:n']}
    rows.append(row)
    pd.DataFrame({'term':fit.params.index,'coefficient':fit.params.values,'HC3_se':fit.bse.values,'p_HC3':fit.pvalues.values,'ci_low':fit.conf_int()[0].values,'ci_high':fit.conf_int()[1].values}).to_csv(O/f'coefficients_{name}.csv',index=False)
    (O/f'summary_{name}.txt').write_text(fit.summary().as_text())
    if name in ['SUBTLEX_with_CD','wordfreq_with_CD']:
        dd=sub.iloc[tr].copy();dd['oof_pred']=oof;dd['oof_resid']=dd.y-dd.oof_pred;dd.to_csv(O/f'oof_{name}.csv',index=False)
    if name=='wordfreq_with_CD':
        sub.to_csv(O/'word_sample.csv',index=False)
        (O/'selected_model.json').write_text(json.dumps({'name':name,'formula':form,'n':len(sub),'train_n':len(tr),'test_n':len(te),'term':'f:n','moderator_term':'p:n','parameters':X.shape[1],'selection':'Prespecified controlled replacement, not selected by metrics.'},indent=2))
        pd.DataFrame({'term':fit.params.index,'VIF':[variance_inflation_factor(X,i) for i in range(X.shape[1])]}).to_csv(O/'selected_vif.csv',index=False)
        pd.DataFrame({'Word':sub.iloc[te].Word,'observed_ms':sub.iloc[te].I_Mean_RT,'predicted_ms':ms}).to_csv(O/'holdout_predictions.csv',index=False)
    print(row,flush=True)
pd.DataFrame(rows).to_csv(O/'model_comparison.csv',index=False)
print('AUDIT',json.dumps(audit),flush=True)
