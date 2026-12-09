"""Trial-level sensitivity: subject-session FE and subject/word two-way clustering.
Uses documented cleaned mirror, excludes its six documented questionable files.
No demographic information is exported.
"""
from pathlib import Path
import zipfile,json,hashlib
import numpy as np,pandas as pd,statsmodels.formula.api as sf
from scipy.stats import t
ROOT=Path(__file__).resolve().parents[2];O=ROOT/'outputs/elp_refinement'
z=zipfile.ZipFile(ROOT/'work/elp_refinement/ldt_raw.zip')
SKIP={'9999.LDT','793DATA.LDT','Data999.LDT','Data1000.LDT','Data1010.LDT','Data1016.LDT'}
parts=[];audit={'source':'https://github.com/dmbates/EnglishLexicon.jl','source_zip_sha256':hashlib.sha256((ROOT/'work/elp_refinement/ldt_raw.zip').read_bytes()).hexdigest(),'skipped_files':sorted(SKIP),'archive_files':len(z.namelist())}
for name in z.namelist():
    if name in SKIP:continue
    rows=[]
    for line in z.read(name).decode('utf-8',errors='replace').splitlines():
        a=line.split(',')
        if len(a)!=6:continue
        try:seq,item,isword,acc,rt=map(int,a[:5])
        except ValueError:continue
        if not (1<=seq<=4000 and isword in [0,1] and acc in [0,1]):continue
        rows.append((seq,isword,acc,rt,a[5]))
    s=pd.DataFrame(rows,columns=['seq','isword','acc','rt','Word'])
    s['subject']=name;s['session']=(s.seq>2000).astype(int)
    parts.append(s)
alltr=pd.concat(parts,ignore_index=True);audit['parsed_trials']=len(alltr);audit['subjects_parsed']=alltr.subject.nunique()
correct=alltr[(alltr.acc==1)&alltr.rt.between(200,3000)].copy()
# Match the published two-stage trimming rule; threshold uses all correct trials.
g=correct.groupby('subject').rt
mean=g.transform('mean');sd=g.transform('std')
correct=correct[(correct.rt-mean).abs()<=3*sd].copy()
audit['correct_trimmed_all_stimuli']=len(correct)
words=pd.read_csv(O/'word_sample.csv',keep_default_na=False,low_memory=False)
for col in words.columns:
    if col not in ['Word','POS','family','split','frequency_band']:words[col]=pd.to_numeric(words[col],errors='coerce')
words=words.reset_index(drop=True);words['wi']=np.arange(len(words))
tr=correct[correct.isword==1].merge(words[['Word','wi']],on='Word',validate='many_to_one')
audit['duplicate_subject_word_rows']=int(tr.duplicated(['subject','Word']).sum())
# Keep the first presentation, independent of RT, if repeated cues occur.
tr=tr.sort_values(['subject','seq']).drop_duplicates(['subject','Word'],keep='first').reset_index(drop=True)
tr['sid']=pd.factorize(tr.subject)[0];tr['fe']=pd.factorize(tr.subject+':'+tr.session.astype(str))[0]
audit.update(trials_model=len(tr),words_model=int(tr.wi.nunique()),subjects_model=int(tr.sid.nunique()),fixed_effect_groups=int(tr.fe.nunique()))
tr[['subject','session','seq','Word','rt','wi','sid','fe']].to_csv(O/'trial_sample.csv.gz',index=False,compression='gzip')
(O/'trial_data_audit.json').write_text(json.dumps(audit,indent=2))
selected=json.load(open(O/'selected_model.json'))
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
(O/'trial_hypothesis.json').write_text(json.dumps(result,indent=2,default=lambda v:v.item()))
pd.DataFrame({'term':names,'coefficient':b,'two_way_se':np.sqrt(np.maximum(np.diag(cov),0))}).to_csv(O/'trial_coefficients.csv',index=False)
print('AUDIT',json.dumps(audit));print('RESULT',json.dumps(result,indent=2,default=lambda v:v.item()))
