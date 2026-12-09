"""Audit the 2018 Whisky Advocate extract; retain row-level decisions."""
import json,re,zipfile,os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'mpl_cache'))
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import t as student_t
from sklearn.model_selection import GroupShuffleSplit,GroupKFold
from sklearn.metrics import r2_score,mean_squared_error,mean_absolute_error
from statsmodels.stats.diagnostic import het_breuschpagan,linear_reset

OUT=ROOT.parents[1]/'outputs'/'whisky_audit';OUT.mkdir(parents=True,exist_ok=True)
SEED=20261208
FORMULAS={
 'baseline':'log_price ~ score_c + abv_c + C(category)',
 'linear_age':'log_price ~ age_c + score_c + abv_c + C(category)',
 'log_age':'log_price ~ log_age_c + score_c + abv_c + C(category)',
 'quadratic_age':'log_price ~ age_c + I(age_c**2) + score_c + abv_c + C(category)',
 'quadratic_log_age':'log_price ~ log_age_c + I(log_age_c**2) + score_c + abv_c + C(category)',
 'age_score_interaction':'log_price ~ log_age_c + I(log_age_c**2) + score_c + log_age_c:score_c + abv_c + C(category)'}

def normalize(s):return re.sub(r'[^a-z0-9]+',' ',str(s).lower()).strip()
def volume(s):
    values=[]
    for m in re.finditer(r'(?i)\b(\d+(?:[.,]\d+)?)\s*(ml|cl|liters?|litres?)\b',s):
        value=float(m[1].replace(',',''));unit=m[2].lower()
        ml=value*(1 if unit=='ml' else 10 if unit=='cl' else 1000)
        if 50<=ml<=2000:values.append(ml)
    return sorted(set(values))

def prepare():
    with zipfile.ZipFile(ROOT.parent/'dataset_screen'/'whisky.zip') as z:d=pd.read_csv(z.open('scotch_review.csv'))
    d=d.rename(columns={'Unnamed: 0':'id','review.point':'score'})
    d['exact_duplicate']=d.drop(columns='id').duplicated()
    p=d.price.astype(str).str.strip()
    d['price_valid']=p.str.fullmatch(r'\$?\s*\d[\d,]*(?:\.\d+)?')
    d['price_usd']=pd.to_numeric(p.where(d.price_valid).str.replace(r'[$,\s]','',regex=True),errors='coerce')
    old_age=d.name.str.extract(r'(?i)\b(\d{1,2})\s*[- ]?\s*year\s*[- ]?\s*old\b',expand=False)
    candidates=d.name.str.findall(r'(?i)\b(\d{1,2})\s*[- ]?\s*(?:years?|yrs?)\b')
    d['age_candidates']=candidates.map(lambda xs:sorted(set(map(int,xs))))
    d['age_uncertain']=d.name.str.contains(r'(?i)aged\s+over|more than|at least|under\s+\d',regex=True)
    d['age']=d.age_candidates.map(lambda xs:float(xs[0]) if len(xs)==1 else np.nan)
    d.loc[d.age_uncertain,'age']=np.nan
    d['age_newly_recovered']=old_age.isna()&d.age.notna()
    abvs=d.name.str.findall(r'(?i)(\d+(?:\.\d+)?)\s*(?:ABV\s*)?%')
    d['abv_candidates']=abvs.map(lambda xs:sorted(set(float(x) for x in xs if 35<=float(x)<=75)))
    d['abv']=d.abv_candidates.map(lambda xs:xs[0] if len(xs)==1 else np.nan)
    d['abv_ambiguous']=d.abv_candidates.map(len)>1
    d['abv_old']=pd.to_numeric(d.name.str.extract(r'(\d+(?:\.\d+)?)\s*%',expand=False),errors='coerce')
    d['volume_mentions_ml']=d.description.map(volume)
    d['volume_flag']=d.volume_mentions_ml.map(bool)|p.str.contains(r'(?i)/liter|/litre|/set')
    explicit=d.name.str.extract(r'(?i)distilled\s+at\s+([^),]+)',expand=False)
    alias={'the glenlivet':'glenlivet','pulteney':'old pulteney','isle of jura':'jura','caol lla':'caol ila',
           'ledaig':'tobermory','longrow':'springbank','hazelburn':'springbank',
           'port charlotte':'bruichladdich','octomore':'bruichladdich'}
    def canon(s):return alias.get(normalize(str(s).split(';')[0]),normalize(str(s).split(';')[0]))
    registry=set(canon(s) for s in explicit.dropna())
    registry.update(['balvenie','glenfiddich','glenmorangie','kilkerran','an cnoc','abhainn dearg','glen deveron'])
    registry.update(alias)
    brands=['johnnie walker','john walker','john walker sons','chivas regal','compass box','dewar',
            'ballantine','buchanan','cutty sark','famous grouse','black grouse','royal salute','j b',
            'grant','label 5','bell','black bottle','hankey bannister','monkey shoulder']
    registry=sorted(registry,key=len,reverse=True)
    def group(row):
        if pd.notna(explicit.loc[row.name]):return canon(explicit.loc[row.name]),'explicit_distillery'
        text=normalize(row['name'])
        for r in registry:
            if re.search(r'\b'+re.escape(r)+r'\b',text):return canon(r),'dictionary_match'
        for b in brands:
            if re.search(r'\b'+re.escape(b)+r'\b',text):return 'brand '+b,'brand_match'
        prefix=re.split(r'[,(\d]',row['name'])[0]
        words=normalize(prefix).split()
        if words and words[0]=='the':words=words[1:]
        return 'unverified '+' '.join(words[:2]),'unverified_prefix'
    groups=d.apply(group,axis=1);d['producer_group']=[g[0] for g in groups];d['group_method']=[g[1] for g in groups]
    d['name_key']=d.name.map(normalize)
    d['eligible_before_volume']=(~d.exact_duplicate)&d.price_valid&(d.price_usd>0)&d.age.between(1,80)&d.abv.notna()&d.score.between(0,100)
    d['eligible_main']=d.eligible_before_volume&~d.volume_flag
    d['exclusion_reason']=''
    for mask,reason in [(d.exact_duplicate,'exact_duplicate'),(~d.price_valid,'ambiguous_price'),
        (d.age.isna(),'no_unambiguous_name_age'),(d.abv.isna(),'missing_or_ambiguous_abv'),(d.volume_flag,'explicit_volume_or_pack')]:
        d.loc[mask,'exclusion_reason']+=reason+';'
    for col in ['age_candidates','abv_candidates','volume_mentions_ml']:d[col]=d[col].map(json.dumps)
    d.drop(columns='description').to_csv(OUT/'row_audit.csv',index=False)
    invalid=d[~d.price_valid][['id','name','price']];invalid.to_csv(OUT/'ambiguous_prices.csv',index=False)
    d[d.volume_flag][['id','name','price','volume_mentions_ml','eligible_before_volume']].to_csv(OUT/'volume_flags.csv',index=False)
    d[d.name_key.duplicated(False)][['id','name','price','score','exact_duplicate']].to_csv(OUT/'repeated_names.csv',index=False)
    def enrich(s):
        s=s.copy();s['log_price']=np.log(s.price_usd);s['score_c']=s.score-90;s['abv_c']=s.abv-46
        s['age_c']=(s.age-15)/10;s['log_age_c']=np.log(s.age/15)
        return s.reset_index(drop=True)
    selection=[]
    for label,mask in [('age_available',d.age.notna()),('age_not_available',d.age.isna())]:
        s=d[mask&d.price_valid&~d.exact_duplicate]
        selection.append({'sample':label,'n':len(s),'median_price':s.price_usd.median(),'median_score':s.score.median(),
                          'single_malt_share':s.category.eq('Single Malt Scotch').mean()})
    pd.DataFrame(selection).to_csv(OUT/'selection_comparison.csv',index=False)
    d[d.age_newly_recovered][['id','name','age']].to_csv(OUT/'recovered_ages.csv',index=False)
    audit={'raw_n':len(d),'source_fields':7,'raw_missing_cells':0,'raw_category_counts':d.category.value_counts().to_dict(),
           'exact_duplicates':int(d.exact_duplicate.sum()),'rows_with_repeated_name':int(d.name_key.duplicated(False).sum()),
           'ambiguous_prices':int((~d.price_valid).sum()),'age_recovered':int(d.age_newly_recovered.sum()),
           'age_available':int(d.age.notna().sum()),'abv_ambiguous':int(d.abv_ambiguous.sum()),
           'abv_old_100pct_rows':int(d.abv_old.eq(100).sum()),
           'volume_flag_rows':int(d.volume_flag.sum()),'eligible_before_volume':int(d.eligible_before_volume.sum()),
           'main_n':int(d.eligible_main.sum()),'main_groups':int(d.loc[d.eligible_main,'producer_group'].nunique()),
           'main_unverified_groups_rows':int((d.eligible_main&d.group_method.eq('unverified_prefix')).sum()),
           'main_group_methods':d.loc[d.eligible_main,'group_method'].value_counts().to_dict(),
           'review_dates_available':False,'reviewer_ids_available':False,'complete_bottle_volume_available':False,
           'source_updated':'2018-06-13','source':'https://www.kaggle.com/datasets/koki25ando/22000-scotch-whisky-reviews',
           'scraper':'https://github.com/koki25ando/Whisky-Data-Scraping/blob/master/whisky.R',
           'grouping_note':'Name-based brand/distillery groups, not corporate ownership. Explicit distillery mentions take precedence. Some multi-brand aliases merged using official distillery descriptions; unverified prefixes flagged.'}
    (OUT/'data_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2))
    return enrich(d[d.eligible_main]),enrich(d[d.eligible_before_volume]),audit

def main():
    d,before,audit=prepare()
    tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED).split(d,groups=d.producer_group))
    d['split']=np.where(d.index.isin(te),'test','train')
    rows=[];coef=[];preds=[];fits={}
    for name,formula in FORMULAS.items():
        m=smf.ols(formula,d.iloc[tr]).fit();p=m.predict(d.iloc[te]);cv=np.zeros(len(tr))
        for a,b in GroupKFold(5).split(d.iloc[tr],groups=d.producer_group.iloc[tr]):
            f=smf.ols(formula,d.iloc[tr[a]]).fit();cv[b]=f.predict(d.iloc[tr[b]])
        full=smf.ols(formula,d).fit(cov_type='HC3');cluster=smf.ols(formula,d).fit(cov_type='cluster',cov_kwds={'groups':d.producer_group})
        fits[name]=(full,cluster)
        ordinary=smf.ols(formula,d).fit()
        rows.append({'model':name,'formula':formula,'n':len(d),'n_train':len(tr),'n_test':len(te),
            'train_r2':m.rsquared,'cv_r2':r2_score(d.log_price.iloc[tr],cv),
            'cv_rmse_log':np.sqrt(mean_squared_error(d.log_price.iloc[tr],cv)),
            'test_r2':r2_score(d.log_price.iloc[te],p),'test_rmse_log':np.sqrt(mean_squared_error(d.log_price.iloc[te],p)),
            'test_mae_log':mean_absolute_error(d.log_price.iloc[te],p),'full_r2':full.rsquared,
            'bp_p':het_breuschpagan(ordinary.resid,ordinary.model.exog)[1],
            'reset_p':float(linear_reset(ordinary,power=2,test_type='fitted',use_f=True,cov_type='HC3').pvalue),
            'parameters':int(full.df_model+1)})
        for term in full.params.index:
            lo,hi=full.conf_int().loc[term]
            coef.append({'model':name,'term':term,'coefficient':full.params[term],'ci_low_hc3':lo,'ci_high_hc3':hi,
                         'p_hc3':full.pvalues[term],'p_cluster':cluster.pvalues[term]})
        for ix,pred in zip(te,p):preds.append({'model':name,'id':d.id.iloc[ix],'actual_log_price':d.log_price.iloc[ix],'predicted_log_price':pred})
        (OUT/f'ols_{name}_hc3.txt').write_text(full.summary().as_text())
    metrics=pd.DataFrame(rows);chosen=metrics.sort_values('cv_rmse_log').iloc[0]['model'];formula=FORMULAS[chosen]
    # Model choice uses training CV; the held-out results are not selection criteria.
    sensitivity=[]
    variants={'including_explicit_volume_flags':before,
              'single_malt_only':d[d.category=='Single Malt Scotch'],
              'ages_up_to_30':d[d.age<=30],
              'verified_name_groups_only':d[d.group_method!='unverified_prefix']}
    # Repeated names can be distinct reviews/releases: average only as sensitivity.
    dedup=d.groupby('name_key',as_index=False).agg({'log_price':'mean','score':'mean','abv':'mean','age':'mean',
                  'category':'first','producer_group':'first'})
    dedup['score_c']=dedup.score-90;dedup['abv_c']=dedup.abv-46;dedup['age_c']=(dedup.age-15)/10;dedup['log_age_c']=np.log(dedup.age/15)
    variants['one_mean_per_repeated_name']=dedup
    for name,s in variants.items():
        s=s.reset_index(drop=True);a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED).split(s,groups=s.producer_group))
        f=smf.ols(formula,s.iloc[a]).fit();p=f.predict(s.iloc[b])
        c=smf.ols(formula,s).fit(cov_type='cluster',cov_kwds={'groups':s.producer_group})
        sensitivity.append({'sample':name,'n':len(s),'groups':s.producer_group.nunique(),'test_r2':r2_score(s.log_price.iloc[b],p),
                            'full_r2':c.rsquared,'score_coefficient':c.params.get('score_c',np.nan)})
    # Influence is reported; influential rows are not deleted from the main model.
    ordinary=smf.ols(formula,d).fit();influence=ordinary.get_influence();cooks=influence.cooks_distance[0]
    infl=d[['id','name','price_usd','age','score','producer_group']].copy();infl['cooks_distance']=cooks
    infl['studentized_residual']=influence.resid_studentized_external
    infl.sort_values('cooks_distance',ascending=False).head(20).to_csv(OUT/'influential_rows.csv',index=False)
    # Stable age-price contrasts on the chosen functional form, holding other fields fixed.
    from patsy import build_design_matrices
    contrasts=[]
    full,cluster=fits[chosen]
    for a,b in [(12,18),(18,25)]:
        s=pd.DataFrame({'age':[a,b],'score_c':[0,0],'abv_c':[0,0],
            'category':['Single Malt Scotch']*2,'age_c':[(a-15)/10,(b-15)/10],
            'log_age_c':[np.log(a/15),np.log(b/15)]})
        X=np.asarray(build_design_matrices([full.model.data.design_info],s)[0]);R=X[1]-X[0]
        estimate=float(R@full.params);se=np.sqrt(R@cluster.cov_params()@R)
        critical=student_t.ppf(.975,d.producer_group.nunique()-1)
        contrasts.append({'age_from':a,'age_to':b,'price_ratio':np.exp(estimate),
            'ci_low_cluster':np.exp(estimate-critical*se),'ci_high_cluster':np.exp(estimate+critical*se)})
    # Same-subset within-producer check; no prediction on unseen producer FE levels.
    counts=d.groupby('producer_group').agg(n=('id','size'),ages=('age','nunique'))
    keep=counts[(counts.n>=5)&(counts.ages>=2)].index
    within=d[(d.category=='Single Malt Scotch')&d.producer_group.isin(keep)].copy()
    # Recheck after restricting to Single Malt.
    good=within.groupby('producer_group').filter(lambda s:len(s)>=5 and s.age.nunique()>=2)
    fe_formula=formula.replace(' + C(category)','')+' + C(producer_group)'
    nofe_formula=formula.replace(' + C(category)','')
    fe=[]
    for name,ff in [('same_subset_without_FE',nofe_formula),('same_subset_with_FE',fe_formula)]:
        f=smf.ols(ff,good).fit(cov_type='cluster',cov_kwds={'groups':good.producer_group})
        fe.append({'model':name,'n':len(good),'groups':good.producer_group.nunique(),'r2':f.rsquared,
                   'score_coefficient':f.params.get('score_c',np.nan),'score_p_cluster':f.pvalues.get('score_c',np.nan)})
        (OUT/f'{name}.txt').write_text(f.summary().as_text())
    d.drop(columns='description').to_csv(OUT/'cleaned_main.csv',index=False)
    metrics.to_csv(OUT/'model_comparison.csv',index=False);pd.DataFrame(coef).to_csv(OUT/'coefficients.csv',index=False)
    pd.DataFrame(preds).to_csv(OUT/'heldout_predictions.csv',index=False)
    pd.DataFrame(sensitivity).to_csv(OUT/'sensitivity.csv',index=False)
    pd.DataFrame(contrasts).to_csv(OUT/'age_price_contrasts.csv',index=False)
    pd.DataFrame(fe).to_csv(OUT/'producer_fixed_effects.csv',index=False)
    summary={'selected_by_training_cv':chosen,'formula':formula,'seed':SEED,'n':len(d),'n_train':len(tr),'n_test':len(te),
        'groups':d.producer_group.nunique(),'cooks_above_4_over_n':int((cooks>4/len(d)).sum()),
        'age_range':[d.age.min(),d.age.max()],'price_range':[d.price_usd.min(),d.price_usd.max()],
        'median_price':d.price_usd.median(),'score_range':[d.score.min(),d.score.max()],
        'core_status':'Exploratory historical catalogue association; unknown bottle volumes and review dates remain unresolved.'}
    (OUT/'model_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,
        default=lambda x:x.item() if isinstance(x,np.generic) else str(x)))
    print(json.dumps(audit,ensure_ascii=False));print(metrics.round(5).to_string(index=False));print('CHOSEN',chosen)
    print('CONTRASTS',contrasts);print('SENSITIVITY',sensitivity);print('FE',fe)

if __name__=='__main__':main()
