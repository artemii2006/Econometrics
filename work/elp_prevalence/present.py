from pathlib import Path
import os,json
R=Path(__file__).resolve().parents[2];O=R/'outputs/elp_prevalence'
os.environ['MPLCONFIGDIR']=str(R/'outputs/elp_refinement/.mplconfig');os.environ['XDG_CACHE_HOME']=str(O/'.cache')
import numpy as np,pandas as pd
from scipy.stats import norm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sel=json.load(open(O/'selected_model.json'));m=pd.read_csv(O/'model_comparison.csv');extra=json.load(open(O/'knownness_neighbor_sensitivity.json'))
old=pd.read_csv(O/'oof_matched_baseline.csv',keep_default_na=False,low_memory=False)
new=pd.read_csv(O/f"oof_{sel['name']}.csv",keep_default_na=False,low_memory=False)
for d in [old,new]:
    for c in ['prev','oof_resid','I_Mean_Accuracy']:d[c]=pd.to_numeric(d[c],errors='coerce')
assert np.array_equal(old.Word.values,new.Word.values)
def bins(d,col):
    sub=d[[col,'oof_resid']].dropna().copy();sub['bin']=pd.qcut(sub[col],12,duplicates='drop')
    g=sub.groupby('bin',observed=True).agg(x=(col,'mean'),mean=('oof_resid','mean'),sd=('oof_resid','std'),n=('oof_resid','size'))
    g['se']=g.sd/np.sqrt(g.n);g['percent']=100*np.expm1(g['mean']);g['low']=100*np.expm1(g['mean']-1.96*g.se);g['high']=100*np.expm1(g['mean']+1.96*g.se)
    return g
fig,ax=plt.subplots(2,2,figsize=(12,8));summary=[]
for label,d,color,title in [('before',old,'#c35b32','Без известности'),('after',new,'#227c9d','С известностью')]:
    for a,col,name in [(ax[0,0],'prev','Известность слова'),(ax[0,1],'I_Mean_Accuracy','Точность ELP: только диагностика')]:
        g=bins(d,col);g.to_csv(O/f'bins_{label}_{col}.csv')
        a.plot(g.x,g.percent,'o-',color=color,label=title,ms=3);a.fill_between(g.x,g.low,g.high,color=color,alpha=.12)
        a.axhline(0,color='gray',lw=.8);a.set(title=name,ylabel='Средний OOF-остаток, %');a.grid(alpha=.15)
        summary.append({'model':label,'variable':col,'min_bin_mean_pct':g.percent.min(),'max_bin_mean_pct':g.percent.max()})
p=np.array([.5,.9,.95,.99,1]);ax[0,0].set_xticks(norm.ppf(.005+.99*p),['50%','90%','95%','99%','100%']);ax[0,0].set_xlabel('Доля знающих: пробит-шкала');ax[0,0].legend();ax[0,1].set_xlabel('Доля правильных ответов')
names=['matched_baseline','prevalence_linear','prevalence_spline'];labels=['Без известности','Линейная известность','Нелинейная известность'];vals=m.set_index('model').loc[names,'cv_r2']
ax[1,0].barh(labels,vals,color=['#c35b32','#66a6b8','#227c9d']);ax[1,0].set(xlim=(0,.75),xlabel='R² групповой CV',title='Одни и те же 22 789 слов')
for i,v in enumerate(vals):ax[1,0].text(v+.001,i,f'{v:.3f}',va='center')
mm=m.set_index('model');coef=[mm.loc['matched_baseline','interaction_coefficient'],mm.loc['prevalence_spline','interaction_coefficient'],extra['frequency_neighbors_coefficient']]
se=[mm.loc['matched_baseline','interaction_se_HC3'],mm.loc['prevalence_spline','interaction_se_HC3'],extra['frequency_neighbors_se']]
ax[1,1].errorbar(np.array(coef)*100,[2,1,0],xerr=np.array(se)*1.96*100,fmt='o',color='#227c9d',capsize=4)
ax[1,1].set_yticks([2,1,0],['Без известности','+ известность','+ известность × соседи']);ax[1,1].axvline(0,color='gray',lw=.8);ax[1,1].set(xlabel='Коэффициент частота × соседи, ×100',title='Как меняется исходная гипотеза')
fig.tight_layout();fig.savefig(O/'prevalence_charts.png',dpi=180);plt.close(fig)
pd.DataFrame(summary).to_csv(O/'residual_pattern_summary.csv',index=False)
print(pd.DataFrame(summary).to_string(index=False))
