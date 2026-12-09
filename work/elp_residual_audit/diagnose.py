from pathlib import Path
import json,os
R=Path(__file__).resolve().parents[2];O=R/'outputs/elp_residual_audit';O.mkdir(exist_ok=True,parents=True)
os.environ['MPLCONFIGDIR']=str(R/'outputs/elp_refinement/.mplconfig');os.environ['XDG_CACHE_HOME']=str(O/'.cache')
import numpy as np,pandas as pd,statsmodels.formula.api as sf
from sklearn.model_selection import GroupKFold
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
d=pd.read_csv(R/'outputs/elp_refinement/word_sample.csv',keep_default_na=False,low_memory=False)
for c in d.columns:
    if c not in ['Word','POS','family','split','frequency_band']:d[c]=pd.to_numeric(d[c],errors='coerce')
d['cd']=np.log10(d.SUBTLCD.where(d.SUBTLCD>0));d['hal']=np.log10(d.Freq_HAL+1)
counts=d[d.split=='development'].POS.value_counts();d['pos_group']=d.POS.where(d.POS.map(counts).fillna(0)>=100,'Other')
sel=json.load(open(R/'outputs/elp_refinement/selected_model.json'));mod=sf.ols(sel['formula'],d);X,y=mod.exog,mod.endog
tr=np.flatnonzero(d.split=='development');te=np.flatnonzero(d.split=='holdout');p=np.full(len(d),np.nan)
for a,b in GroupKFold(5).split(d.iloc[tr],groups=d.iloc[tr].family):
    coef=np.linalg.lstsq(X[tr[a]],y[tr[a]],rcond=None)[0];p[tr[b]]=X[tr[b]]@coef
d['oof_pred']=p;d['oof_resid']=y-p
d.to_csv(O/'diagnostic_sample.csv',index=False)
dev=d.iloc[tr].copy()
def bins(data,x,y='oof_resid',q=15):
    sub=data[[x,y]].dropna().copy()
    if sub[x].nunique()<=q:sub['bin']=sub[x]
    else:sub['bin']=pd.qcut(sub[x],q=q,duplicates='drop')
    g=sub.groupby('bin',observed=True).agg(x=(x,'mean'),mean=(y,'mean'),sd=(y,'std'),n=(y,'size')).reset_index(drop=True)
    g['se']=g.sd/np.sqrt(g.n);g['percent']=100*np.expm1(g['mean']);g['low']=100*np.expm1(g['mean']-1.96*g.se);g['high']=100*np.expm1(g['mean']+1.96*g.se)
    return g
variables=[('oof_pred','Predicted log mean RT'),('f','Log10 frequency'),('Length','Letters'),('aoa','Age of acquisition - 10'),('Ortho_N','Orthographic neighbors'),('NSyll','Syllables'),('NMorph','Morphemes'),('cd','Log10 contextual diversity'),('OLD','Mean distance to 20 neighbors'),('Phono_N','Phonological neighbors'),('I_Mean_Accuracy','Accuracy (diagnostic only)'),('Obs','Correct responses (diagnostic only)')]
fig,axes=plt.subplots(3,4,figsize=(17,11));summ=[]
for ax,(col,title) in zip(axes.flat,variables):
    b=bins(dev,col);b.to_csv(O/f'bins_{col}.csv',index=False)
    usable=b[b.n>=100]
    ax.errorbar(usable.x,usable.percent,yerr=[usable.percent-usable.low,usable.high-usable.percent],fmt='o-',ms=3,capsize=2,color='#227c9d')
    ax.axhline(0,color='gray',lw=.8);ax.set(title=title,ylabel='Mean OOF residual, %');ax.grid(alpha=.15)
    valid=dev[[col,'oof_resid']].dropna();corr=spearmanr(valid[col],valid.oof_resid)
    summ.append({'variable':col,'spearman':corr.statistic,'min_bin_mean_pct':usable.percent.min(),'max_bin_mean_pct':usable.percent.max(),'coverage':len(valid)})
fig.suptitle('Development-only out-of-fold residuals; positive = model predicts too fast',fontsize=15)
fig.tight_layout(rect=(0,0,1,.97));fig.savefig(O/'residual_panels.png',dpi=150);plt.close(fig)
pd.DataFrame(summ).to_csv(O/'residual_pattern_summary.csv',index=False)

pairs=[('f','Ortho_N'),('Length','Ortho_N'),('aoa','f'),('f','cd'),('Length','OLD'),('Ortho_N','Phono_N')]
fig,axes=plt.subplots(2,3,figsize=(16,9))
for ax,(x,z) in zip(axes.flat,pairs):
    sub=dev[[x,z,'oof_resid']].dropna().copy();sub['xb']=pd.qcut(sub[x],5,duplicates='drop');sub['zb']=pd.qcut(sub[z],5,duplicates='drop')
    g=sub.groupby(['zb','xb'],observed=False).oof_resid.agg(['mean','count']);v=(100*np.expm1(g['mean'])).where(g['count']>=100).unstack();n=g['count'].unstack()
    im=ax.imshow(v.to_numpy(),aspect='auto',origin='lower',cmap='RdBu_r',vmin=-5,vmax=5)
    ax.set_xticks(range(len(v.columns)),[str(c) for c in v.columns],rotation=35,ha='right',fontsize=8)
    ax.set_yticks(range(len(v.index)),[str(c) for c in v.index],fontsize=8);ax.set(xlabel=x,ylabel=z)
    for i in range(len(v.index)):
        for j in range(len(v.columns)):
            if np.isfinite(v.iloc[i,j]):ax.text(j,i,f'{v.iloc[i,j]:.1f}%\nn={n.iloc[i,j]}',ha='center',va='center',fontsize=8)
fig.subplots_adjust(wspace=.7,hspace=.6,right=.89)
cax=fig.add_axes([.93,.2,.015,.6]);fig.colorbar(im,cax=cax,label='Mean OOF residual, %')
fig.savefig(O/'residual_interactions.png',dpi=150);plt.close(fig)
g=dev.groupby('pos_group').oof_resid.agg(['mean','count','std']);g['percent']=100*np.expm1(g['mean']);g.to_csv(O/'residual_POS.csv')
print(pd.DataFrame(summ).to_string(index=False));print('POS',g.to_string());print('MISSING',d[['cd','OLD','Phono_N']].isna().sum().to_dict())
