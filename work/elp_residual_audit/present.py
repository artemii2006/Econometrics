from pathlib import Path
import json,os,html
R=Path(__file__).resolve().parents[2];O=R/'outputs/elp_residual_audit'
os.environ['MPLCONFIGDIR']=str(R/'outputs/elp_refinement/.mplconfig');os.environ['XDG_CACHE_HOME']=str(O/'.cache')
import numpy as np,pandas as pd,statsmodels.formula.api as sf
from sklearn.model_selection import GroupKFold
from patsy import build_design_matrices
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
d=pd.read_csv(O/'word_sample.csv',keep_default_na=False,low_memory=False)
for c in d.columns:
    if c not in ['Word','POS','family','split','frequency_band','pos_group']:d[c]=pd.to_numeric(d[c],errors='coerce')
s=json.load(open(O/'recommended_model.json'));mod=sf.ols(s['formula'],d);f=mod.fit(cov_type='HC3');X,y=mod.exog,mod.endog
assert np.linalg.matrix_rank(X)==X.shape[1]
tr=np.flatnonzero(d.split=='development');te=np.flatnonzero(d.split=='holdout');p=np.full(len(d),np.nan)
for a,b in GroupKFold(5).split(d.iloc[tr],groups=d.iloc[tr].family):
    coef=np.linalg.lstsq(X[tr[a]],y[tr[a]],rcond=None)[0];p[tr[b]]=X[tr[b]]@coef
dev=d.iloc[tr].copy();dev['oof_pred']=p[tr];dev['oof_resid']=dev.y-dev.oof_pred
dev.to_csv(O/'oof_lexical_controls.csv',index=False)
old=pd.read_csv(O/'oof_original.csv',keep_default_na=False,low_memory=False)
for c in ['f','cd','OLD','oof_resid','oof_pred']:old[c]=pd.to_numeric(old[c],errors='coerce')
assert np.array_equal(old.Word.values,dev.Word.values)
cm=sf.ols('cd ~ bs(f,df=4)',dev).fit();context_gap=dev.cd-cm.fittedvalues
dev['context_gap']=context_gap;old['context_gap']=context_gap.values
def bins(data,x,q=12):
    sub=data[[x,'oof_resid']].dropna().copy()
    sub['bin']=pd.qcut(sub[x],q=q,duplicates='drop')
    g=sub.groupby('bin',observed=True).agg(x=(x,'mean'),mean=('oof_resid','mean'),sd=('oof_resid','std'),n=('oof_resid','size'))
    g['se']=g.sd/np.sqrt(g.n);g['percent']=100*np.expm1(g['mean']);g['low']=100*np.expm1(g['mean']-1.96*g.se);g['high']=100*np.expm1(g['mean']+1.96*g.se)
    return g.reset_index(drop=True)
fig,axes=plt.subplots(2,2,figsize=(12,8.5));summ=[]
for name,data,color,label in [('original',old,'#c35b32','До исправления'),('lexical_controls',dev,'#227c9d','После исправления')]:
    for ax,col,title,xlabel in zip([axes[0,0],axes[0,1],axes[1,0]],['OLD','context_gap','oof_pred'],['Близость слова к остальному словарю','Разнообразие контекстов при данной частоте','Остатки относительно прогноза'],['OLD20: больше = меньше похожих слов','log10(CD) минус ожидаемое по частоте','Предсказанный log RT']):
        g=bins(data,col);g.to_csv(O/f'before_after_{name}_{col}.csv',index=False)
        ax.plot(g.x,g.percent,'o-',color=color,label=label,ms=3);ax.fill_between(g.x,g.low,g.high,color=color,alpha=.12)
        ax.set(title=title,xlabel=xlabel,ylabel='Средний остаток, %');ax.axhline(0,color='gray',lw=.8);ax.grid(alpha=.15)
        summ.append({'model':name,'variable':col,'min_bin_mean_pct':g.percent.min(),'max_bin_mean_pct':g.percent.max()})
    groups=data.groupby('pos_group').oof_resid.agg(['mean','count','std'])
    levels=['JJ','NN','NN|VB','VB','VB|JJ','Other'];groups=groups.reindex(levels)
    vals=100*np.expm1(groups['mean']);se=100*groups['std']/np.sqrt(groups['count'])
    axes[1,1].errorbar(np.arange(len(levels))+(-.08 if name=='original' else .08),vals,yerr=1.96*se,fmt='o',ms=4,capsize=3,color=color,label=label)
axes[0,0].legend();axes[1,1].set_xticks(range(len(levels)),levels);axes[1,1].set(title='Группы частей речи',ylabel='Средний остаток, %');axes[1,1].axhline(0,color='gray',lw=.8);axes[1,1].grid(alpha=.15)
fig.suptitle('Остатки вне обучения: положительные = модель предсказывает слишком быстро',fontsize=12)
fig.tight_layout(rect=(0,0,1,.96));fig.savefig(O/'before_after_residuals.png',dpi=180);plt.close(fig)
pd.DataFrame(summ).to_csv(O/'before_after_pattern_summary.csv',index=False)
effects=[]
for freq in [.1,1,10,100]:
    # Keep contextual diversity in the observed range for the chosen frequency.
    nearby=d[(d.f-np.log10(freq)).abs()<.3]
    cd_value=float(nearby.cd.median())
    rows=[]
    for n in [0,5]:
        rows.append({'f':np.log10(freq),'l':-3,'Length':5,'n':n/5,'aoa':0,'NSyll':2,'NMorph':1,'OLD':2.5,'cd':cd_value,'pn':np.log1p(5),'pos_group':'NN'})
    mat=np.asarray(build_design_matrices([f.model.data.design_info],pd.DataFrame(rows))[0]);C=mat[1]-mat[0];b=float(C@f.params);se=np.sqrt(C@f.cov_params()@C)
    effects.append({'frequency_per_million':freq,'context_diversity_pct_used':10**cd_value,'percent':100*np.expm1(b),'ci_low':100*np.expm1(b-1.96*se),'ci_high':100*np.expm1(b+1.96*se)})
pd.DataFrame(effects).to_csv(O/'neighbor_contrasts.csv',index=False)
pd.DataFrame({'term':f.params.index,'coefficient':f.params.values,'HC3_se':f.bse.values,'p_HC3':f.pvalues.values}).to_csv(O/'recommended_coefficients.csv',index=False)
print(pd.DataFrame(summ).to_string(index=False));print(pd.DataFrame(effects).to_string(index=False))
