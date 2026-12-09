from pathlib import Path
import json
import numpy as np,pandas as pd,statsmodels.api as sm,statsmodels.formula.api as sf
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score,mean_absolute_error
R=Path(__file__).resolve().parents[2];O=R/'outputs/elp_residual_audit'
d=pd.read_csv(O/'diagnostic_sample.csv',keep_default_na=False,low_memory=False)
for c in d.columns:
    if c not in ['Word','POS','family','split','frequency_band','pos_group']:d[c]=pd.to_numeric(d[c],errors='coerce')
d['pn']=np.log1p(d.Phono_N)
original=json.load(open(R/'outputs/elp_refinement/selected_model.json'))['formula']
OLD='bs(OLD,df=4)';CD='bs(cd,df=4)';P='bs(pn,knots=(1,),lower_bound=0,upper_bound=4)'
forms={
 'original':original,
 'distance':original+f'+{OLD}',
 'context_diversity':original+f'+{CD}',
 'distance_context':original+f'+{OLD}+{CD}',
 'lexical_controls':original+f'+{OLD}+{CD}+{P}+C(pos_group)',
 'distance_length':original+f'+{OLD}+{CD}+{P}+C(pos_group)+{OLD}:bs(Length,df=4)',
 'context_frequency':original+f'+{OLD}+{CD}+{P}+C(pos_group)+{OLD}:bs(Length,df=4)+{CD}:bs(f,df=4)',
 'compact_polynomial':'y ~ f+I(f**2)+l+I(l**2)+aoa+I(aoa**2)+n+I(n**2)+f:l+f:aoa+l:aoa+f:n+NSyll+NMorph+OLD+I(OLD**2)+cd+I(cd**2)+pn+C(pos_group)',
}
(O/'candidate_protocol.json').write_text(json.dumps({'forms':forms,'selection':'Highest 5-fold development family-grouped CV R2, not RESET. Candidates are exploratory and motivated by development OOF residual plots. Prior holdout is reused and cannot be treated as independent confirmation.','excluded_controls':['I_Mean_Accuracy','Obs'],'reason_excluded':'These are behavioral outcomes / correct-response counts from the same experiment.'},indent=2))
tr=np.flatnonzero(d.split=='development');te=np.flatnonzero(d.split=='holdout');cv=list(GroupKFold(5).split(d.iloc[tr],groups=d.iloc[tr].family))
def reset(fit):
    X=fit.model.exog;y=fit.model.endog;p=np.asarray(fit.fittedvalues);p=(p-p.mean())/p.std()
    E=np.column_stack([p**2,p**3]);E-=X@np.linalg.lstsq(X,E,rcond=None)[0];Q,_=np.linalg.qr(E)
    a=sm.OLS(y,np.column_stack([X,Q*np.sqrt(len(y))])).fit(cov_type='HC3')
    T=np.zeros((2,len(a.params)));T[:,-2:]=np.eye(2)
    return float(a.wald_test(T,use_f=True,scalar=True).pvalue)
rows=[];fits={};Xs={};oofs={};holdouts={}
for name,formula in forms.items():
    mod=sf.ols(formula,d);X,y=mod.exog,mod.endog
    cond=np.linalg.cond(X);rank=np.linalg.matrix_rank(X)
    if rank<X.shape[1] or cond>1e10:
        rows.append({'model':name,'invalid_design':True,'rank':rank,'parameters':X.shape[1],'condition_number':cond});continue
    f=mod.fit(cov_type='HC3');fits[name]=f;Xs[name]=X
    oof=np.empty(len(tr));scores=[]
    for tri,vai in cv:
        b=np.linalg.lstsq(X[tr[tri]],y[tr[tri]],rcond=None)[0]
        oof[vai]=X[tr[vai]]@b;scores.append(r2_score(y[tr[vai]],oof[vai]))
    oofs[name]=oof
    rows.append({'model':name,'n':len(d),'parameters':X.shape[1],'condition_number':cond,'cv_r2':r2_score(y[tr],oof),'cv_fold_sd':np.std(scores,ddof=1),'r2':f.rsquared,
        'interaction_coefficient':f.params['f:n'],'interaction_se_HC3':f.bse['f:n'],'interaction_p_HC3':f.pvalues['f:n'],'reset_2_3_p':reset(f)})
    print(rows[-1],flush=True)
metrics=pd.DataFrame(rows);chosen=metrics.sort_values('cv_r2',ascending=False).iloc[0].model
metrics['selected_by_dev_cv']=metrics.model==chosen
for i,row in metrics.iterrows():
    name=row.model
    if name not in fits:continue
    f=fits[name];X=Xs[name];y=f.model.endog;b=np.linalg.lstsq(X[tr],y[tr],rcond=None)[0];pred=X[te]@b
    smear=np.exp(y[tr]-X[tr]@b).mean();ms=np.exp(pred)*smear
    metrics.loc[i,'test_r2_log']=r2_score(y[te],pred);metrics.loc[i,'test_mae_ms']=mean_absolute_error(d.iloc[te].I_Mean_RT,ms)
    holdouts[name]=ms
metrics.to_csv(O/'model_comparison.csv',index=False)
f=fits[chosen]
(O/'selected_model.json').write_text(json.dumps({'name':chosen,'formula':forms[chosen],'n':len(d),'train_n':len(tr),'test_n':len(te),'term':'f:n'},indent=2))
(O/'recommended_model.json').write_text(json.dumps({'name':'lexical_controls','formula':forms['lexical_controls'],'n':len(d),'train_n':len(tr),'test_n':len(te),'term':'f:n','reason':'Exploratory parsimony/stability recommendation: about 0.001 lower development CV R2 than 106-parameter model, 90 parameters instead of 106 and much lower condition number. Recommendation is not selected by RESET p-value.'},indent=2))
(O/'selected_summary.txt').write_text(f.summary().as_text())
pd.DataFrame({'term':f.params.index,'coefficient':f.params.values,'HC3_se':f.bse.values,'p_HC3':f.pvalues.values}).to_csv(O/'selected_coefficients.csv',index=False)
d.to_csv(O/'word_sample.csv',index=False)
for name in set(['original','lexical_controls',chosen]):
    dd=d.iloc[tr].copy();dd['oof_pred']=oofs[name];dd['oof_resid']=dd.y-dd.oof_pred;dd.to_csv(O/f'oof_{name}.csv',index=False)
pd.DataFrame({'Word':d.iloc[te].Word,'observed_ms':d.iloc[te].I_Mean_RT,'predicted_ms':holdouts[chosen]}).to_csv(O/'holdout_predictions.csv',index=False)
print('SELECTED',chosen,flush=True);print(metrics.to_string(index=False),flush=True)
