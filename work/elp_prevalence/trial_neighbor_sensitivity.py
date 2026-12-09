from pathlib import Path
import json
import numpy as np,pandas as pd,statsmodels.formula.api as sf
from scipy.stats import t
ROOT=Path(__file__).resolve().parents[2];O=ROOT/'outputs/elp_prevalence'
tr=pd.read_csv(ROOT/'outputs/elp_refinement/trial_sample.csv.gz',keep_default_na=False)
words=pd.read_csv(O/'word_sample.csv',keep_default_na=False,low_memory=False)
for c in words.columns:
    if c not in ['Word','POS','family','split','frequency_band','pos_group','key','Word_norm']:words[c]=pd.to_numeric(words[c],errors='coerce')
audit=json.load(open(ROOT/'outputs/elp_refinement/trial_data_audit.json'))
# Remap old word indices after the independent-norm complete-case restriction.
map_wi=np.full(int(tr.wi.max())+1,-1,dtype=int)
map_wi[words.original_wi.to_numpy(dtype=int)]=np.arange(len(words))
new_wi=map_wi[tr.wi.to_numpy()]
tr=tr.loc[new_wi>=0].copy()
tr['wi']=new_wi[new_wi>=0]
tr['sid']=pd.factorize(tr.subject)[0]
tr['fe']=pd.factorize(tr.subject+':'+tr.session.astype(str))[0]
assert tr.Word.to_numpy().tolist()==words.Word.iloc[tr.wi.to_numpy()].to_numpy().tolist()
selected=json.load(open(O/'neighbor_sensitivity_model.json'))
formula=selected['formula'];wordmod=sf.ols(formula,words)
keep=[i for i,n in enumerate(wordmod.exog_names) if n!='Intercept']
Xw=wordmod.exog[:,keep];names=[wordmod.exog_names[i] for i in keep]+['trial_position','trial_position_squared']
wi=tr.wi.to_numpy();sid=tr.sid.to_numpy();fe=tr.fe.to_numpy();y=np.log(tr.rt.to_numpy())
q=((tr.seq.to_numpy()-1)%2000)/2000-.5
N=len(tr);K=len(names);S=sid.max()+1;G=wi.max()+1;H=fe.max()+1
counts=np.bincount(fe,minlength=H);ys=np.bincount(fe,weights=y,minlength=H);ym=ys/counts
xs=np.zeros((H,K));xx=np.zeros((K,K));xy=np.zeros(K)
batch=20000
def matrix(lo,hi):return np.column_stack([Xw[wi[lo:hi]],q[lo:hi],q[lo:hi]**2])
for lo in range(0,N,batch):
    hi=min(lo+batch,N);X=matrix(lo,hi);np.add.at(xs,fe[lo:hi],X)
    xx+=X.T@X;xy+=X.T@y[lo:hi]
xm=xs/counts[:,None];xx-=xm.T@(xm*counts[:,None]);xy-=xs.T@ym
assert np.linalg.matrix_rank(xx)==K
b=np.linalg.solve(xx,xy);bread=np.linalg.inv(xx)
ss=np.zeros((S,K));sw=np.zeros((G,K));meat_intersection=np.zeros((K,K));sse=0.;sst=0.
word_y=np.zeros(G);word_pred=np.zeros(G);word_n=np.zeros(G)
for lo in range(0,N,batch):
    hi=min(lo+batch,N);X=matrix(lo,hi);Xc=X-xm[fe[lo:hi]];yc=y[lo:hi]-ym[fe[lo:hi]]
    u=yc-Xc@b;score=Xc*u[:,None]
    np.add.at(ss,sid[lo:hi],score);np.add.at(sw,wi[lo:hi],score)
    meat_intersection+=score.T@score;sse+=float(u@u);sst+=float(yc@yc)
    np.add.at(word_y,wi[lo:hi],yc);np.add.at(word_pred,wi[lo:hi],Xc@b);np.add.at(word_n,wi[lo:hi],1)
# Finite sample factors include absorbed subject-session fixed effects.
observed_words=int((word_n>0).sum());df_model=K+H
common=(N-1)/(N-df_model)
cov_s=bread@((ss.T@ss)*common*S/(S-1))@bread
cov_w=bread@((sw.T@sw)*common*observed_words/(observed_words-1))@bread
cov_i=bread@(meat_intersection*common*N/(N-1))@bread
cov=cov_s+cov_w-cov_i
term=selected['term'];j=names.index(term);se=np.sqrt(cov[j,j]);df=min(S,observed_words)-1
crit=t.ppf(.975,df);p=2*t.sf(abs(b[j]/se),df)
result=dict(model='subject-session FE, trial position, word covariates',formula=formula,
            term=term,n=N,subjects=S,words=observed_words,fixed_effect_groups=H,
            coefficient=float(b[j]),se_two_way=float(se),p_two_way=float(p),
            ci_low=float(b[j]-crit*se),ci_high=float(b[j]+crit*se),
            se_subject_only=float(np.sqrt(cov_s[j,j])),se_word_only=float(np.sqrt(cov_w[j,j])),
            within_r2=1-sse/sst,df_inference=df,
            note='Outcome is individual log RT, not log of word mean RT. R2 is trial-level within FE and is not comparable with word-level R2. Subject file is the identifier; documented duplicate/questionable files excluded. Two-way inclusion-exclusion covariance, subject-session FE degrees of freedom included.')
jj=names.index('prev:n');ss2=np.sqrt(cov[jj,jj])
result['knownness_neighbor_coefficient']=float(b[jj])
result['knownness_neighbor_se_two_way']=float(ss2)
result['knownness_neighbor_p_two_way']=float(2*t.sf(abs(b[jj]/ss2),df))
result['knownness_neighbor_ci_low']=float(b[jj]-crit*ss2)
result['knownness_neighbor_ci_high']=float(b[jj]+crit*ss2)
(O/'trial_neighbor_sensitivity.json').write_text(json.dumps(result,indent=2,default=lambda v:v.item()))
pd.DataFrame({'term':names,'coefficient':b,'two_way_se':np.sqrt(np.maximum(np.diag(cov),0))}).to_csv(O/'trial_coefficients.csv',index=False)
print('AUDIT',json.dumps(audit));print('RESULT',json.dumps(result,indent=2,default=lambda v:v.item()))
