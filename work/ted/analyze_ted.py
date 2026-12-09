"""Exploratory paired-language OLS comparison. No test-set feature selection."""
import ast
import html
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parents[1] / 'outputs' / 'ted_regression'
OUT.mkdir(parents=True, exist_ok=True)
WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*", re.UNICODE)
FEATURES = ['mean_word_length', 'mean_sentence_length', 'mattr_50',
            'questions_per_100_words', 'numbers_per_100_words',
            'i_per_100_words', 'we_per_100_words', 'log_word_count']
LABELS = {'mean_word_length': 'Mean word length', 'mean_sentence_length': 'Mean sentence length',
          'mattr_50': 'Lexical diversity (MATTR-50)', 'questions_per_100_words': 'Questions / 100 words',
          'numbers_per_100_words': 'Numbers / 100 words', 'i_per_100_words': 'I / ich per 100 words',
          'we_per_100_words': 'We / wir per 100 words', 'log_word_count': 'Log word count'}

def features(text, lang):
    t = unicodedata.normalize('NFKC', html.unescape(str(text))).replace('’', "'")
    t = re.sub(r'[\[(]\s*(?:laughter|applause|laughs|laughing|music|cheering|gelächter|lachen|applaus|musik|beifall)\s*[\])]', ' ', t, flags=re.I)
    words = [w.lower() for w in WORD.findall(t)]
    n = len(words)
    if n < 100:
        return None
    ns = sum(bool(WORD.search(x)) for x in re.split(r'[.!?]+(?:["”»\'])*(?:\s+|$)', t))
    counts = Counter(words[:50]); distinct = [len(counts)]
    for j in range(50, n):
        counts[words[j-50]] -= 1
        if counts[words[j-50]] == 0:
            del counts[words[j-50]]
        counts[words[j]] += 1
        distinct.append(len(counts))
    lens = [sum(c.isalpha() for c in w) for w in words]
    return {'word_count': n, 'mean_word_length': np.mean(lens),
            'long_word_share': np.mean(np.array(lens) >= 8),
            'mean_sentence_length': n / max(ns, 1), 'mattr_50': np.mean(distinct)/50,
            'questions_per_100_words': t.count('?')*100/n,
            'numbers_per_100_words': len(re.findall(r'\b\d+(?:[.,]\d+)*\b', t))*100/n,
            'i_per_100_words': sum(w in ({'i', "i'm", "i've", "i'll", "i'd"} if lang == 'en' else {'ich'}) for w in words)*100/n,
            'we_per_100_words': sum(w in ({'we', "we're", "we've", "we'll", "we'd"} if lang == 'en' else {'wir'}) for w in words)*100/n,
            'log_word_count': np.log(n)}

def event_type(event):
    e = str(event).lower()
    if 'ted-ed' in e or 'ted ed' in e:
        return 'TED-Ed'
    if 'tedx' in e:
        return 'TEDx'
    if e.startswith('ted'):
        return 'TED'
    return 'Other'

def fit_design(X, y, train, valid):
    mu, sd = X.iloc[train].mean(), X.iloc[train].std(ddof=0).replace(0, 1)
    a = sm.add_constant((X.iloc[train]-mu)/sd, has_constant='add')
    b = sm.add_constant((X.iloc[valid]-mu)/sd, has_constant='add')
    model = sm.OLS(y.iloc[train], a).fit()
    return model, model.predict(b), mu, sd

def main():
    d = pd.read_pickle(ROOT/'paired_clean.pkl').sort_values('talk_id').reset_index(drop=True)
    d['published_date'] = pd.to_datetime(d.published_date)
    d['age_days'] = (pd.Timestamp('2020-05-01')-d.published_date).dt.days
    d = d[(d.duration>=60)&(d.views>0)&(d.age_days>0)].copy().reset_index(drop=True)
    for lang in ['en', 'de']:
        rows = [features(t,lang) for t in d['transcript_'+lang]]
        f = pd.DataFrame([r or {} for r in rows]).add_suffix('_'+lang)
        d = pd.concat([d, f],axis=1)
    d = d.dropna(subset=[f'{f}_{l}' for f in FEATURES for l in ['en','de']]).reset_index(drop=True)
    assert d.talk_id.is_unique
    d['log_views'] = np.log1p(d.views)
    d['log_age'] = np.log1p(d.age_days)
    # Centering the square reduces avoidable collinearity; no outcome is used.
    d['log_age_centered_squared'] = (d.log_age - np.log(365*5))**2
    d['log_duration'] = np.log(d.duration)
    d['event_type'] = d.event.map(event_type)
    d['speaker_group'] = d.speaker_1.fillna(d.talk_id.astype(str))
    train,test = next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=20261208).split(d,groups=d.speaker_group))
    assert not set(d.speaker_group.iloc[train]) & set(d.speaker_group.iloc[test])
    topic_lists = d.topics.map(ast.literal_eval)
    top_topics = [x for x,n in Counter(t for ts in topic_lists.iloc[train] for t in ts).most_common(15)]
    controls = d[['log_age','log_age_centered_squared','log_duration']].copy()
    for typ in ['TED-Ed','TEDx','Other']:
        controls['event_'+typ] = (d.event_type==typ).astype(float)
    for t in top_topics:
        controls['topic_'+t] = topic_lists.map(lambda ts: float(t in ts))
    # Drop a column only when it is constant in the training data.
    controls = controls.loc[:,controls.iloc[train].nunique()>1]
    designs = {'Controls': controls,
               'English': pd.concat([controls,d[[f+'_en' for f in FEATURES]]],axis=1),
               'German': pd.concat([controls,d[[f+'_de' for f in FEATURES]]],axis=1),
               'English + German': pd.concat([controls,d[[f+'_'+l for l in ['en','de'] for f in FEATURES]]],axis=1)}
    y = d.log_views
    metrics=[]; full_models={}; preds={}; diagnostics=[]; coefficients=[]; cvrows=[]
    for name,X in designs.items():
        model,pred,mu,sd=fit_design(X,y,train,test)
        preds[name]=np.asarray(pred)
        metrics.append({'model':name,'n_train':len(train),'n_test':len(test),
                        'train_r2':model.rsquared,'test_r2':r2_score(y.iloc[test],pred),
                        'test_rmse_log':np.sqrt(mean_squared_error(y.iloc[test],pred)),
                        'test_mae_log':mean_absolute_error(y.iloc[test],pred),
                        'parameters_including_intercept':X.shape[1]+1})
        # Five-fold validation stays entirely within the training partition.
        cv_pred=np.zeros(len(train)); local_groups=d.speaker_group.iloc[train]
        for fold,(a,b) in enumerate(GroupKFold(5).split(X.iloc[train],groups=local_groups),1):
            _,p,_,_=fit_design(X,y,train[a],train[b]);cv_pred[b]=p
            cvrows.append({'model':name,'fold':fold,'r2':r2_score(y.iloc[train[b]],p),
                           'rmse_log':np.sqrt(mean_squared_error(y.iloc[train[b]],p))})
        metrics[-1]['cv_oof_r2']=r2_score(y.iloc[train],cv_pred)
        metrics[-1]['cv_oof_rmse_log']=np.sqrt(mean_squared_error(y.iloc[train],cv_pred))
        # Full-sample fits are exploratory association estimates, distinct from held-out predictions.
        full_mu,full_sd=X.mean(),X.std(ddof=0).replace(0,1)
        full_X=sm.add_constant((X-full_mu)/full_sd,has_constant='add')
        ordinary=sm.OLS(y,full_X).fit()
        robust=ordinary.get_robustcov_results(cov_type='HC3')
        cluster=ordinary.get_robustcov_results(cov_type='cluster',groups=d.speaker_group)
        full_models[name]=ordinary
        for j,c in enumerate(full_X.columns):
            if c.endswith(('_en','_de')):
                ci=robust.conf_int()[j]
                coefficients.append({'model':name,'feature':c,'coef_per_sd':robust.params[j],
                    'coef_per_original_unit':robust.params[j]/full_sd[c],
                    'ci_low_per_sd':ci[0],'ci_high_per_sd':ci[1],
                    'p_hc3':robust.pvalues[j],'p_speaker_cluster':cluster.pvalues[j],
                    'sd_feature':full_sd[c]})
        bp=het_breuschpagan(ordinary.resid,ordinary.model.exog)
        reset=linear_reset(ordinary,power=2,test_type='fitted',use_f=True,cov_type='HC3')
        txtcols=[c for c in X if c.endswith(('_en','_de'))]
        idx=[list(full_X).index(c) for c in txtcols]
        if idx:
            R=np.eye(full_X.shape[1])[idx]
            joint=robust.wald_test(R,scalar=True)
            joint_p=float(joint.pvalue)
        else:joint_p=None
        vif=[(c,float(variance_inflation_factor(full_X.values,j))) for j,c in enumerate(full_X.columns) if c in txtcols]
        diagnostics.append({'model':name,'full_sample_r2':ordinary.rsquared,
            'bp_koenker_p':bp[1],'reset_hc3_p':float(reset.pvalue),'joint_text_hc3_p':joint_p,
            'text_vif':dict(vif),'condition_number':ordinary.condition_number})
        slug=name.lower().replace(' + ','_plus_').replace(' ','_')
        (OUT/f'ols_{slug}_hc3.txt').write_text(robust.summary(xname=list(full_X)).as_text())
    metrics=pd.DataFrame(metrics);metrics.to_csv(OUT/'model_comparison.csv',index=False)
    pd.DataFrame(cvrows).to_csv(OUT/'training_cross_validation.csv',index=False)
    coef=pd.DataFrame(coefficients)
    primary=coef.model.isin(['English','German'])
    coef.loc[primary,'p_bh_16_primary']=multipletests(coef.loc[primary,'p_hc3'],method='fdr_bh')[1]
    coef.to_csv(OUT/'text_coefficients.csv',index=False)
    # Paired, speaker-cluster bootstrap for the held-out RMSE difference.
    test_groups=d.speaker_group.iloc[test].to_numpy(); groups=np.unique(test_groups)
    group_indices={g:np.flatnonzero(test_groups==g) for g in groups}
    rng=np.random.default_rng(20261208); deltas=[]
    yt=y.iloc[test].to_numpy()
    for _ in range(2000):
        ix=np.concatenate([group_indices[g] for g in rng.choice(groups,size=len(groups),replace=True)])
        deltas.append(np.sqrt(np.mean((yt[ix]-preds['German'][ix])**2))-
                      np.sqrt(np.mean((yt[ix]-preds['English'][ix])**2)))
    bootstrap={'delta_definition':'German RMSE minus English RMSE; negative favors German',
               'point':float(metrics.set_index('model').loc['German','test_rmse_log']-metrics.set_index('model').loc['English','test_rmse_log']),
               'ci95':np.quantile(deltas,[.025,.975]).tolist(),'replicates':2000}
    word_corr=stats.pearsonr(d.mean_word_length_en,d.mean_word_length_de)
    audit={'n':len(d),'n_train':len(train),'n_test':len(test),'speaker_groups':d.speaker_group.nunique(),
           'train_test_speaker_overlap':0,'random_seed':20261208,'snapshot':'2020-05-01',
           'publication_min':str(d.published_date.min().date()),'publication_max':str(d.published_date.max().date()),
           'event_counts':d.event_type.value_counts().to_dict(),'top_topics':top_topics,
           'mean_word_length_correlation':float(word_corr.statistic),
           'mean_word_length_mean_en':d.mean_word_length_en.mean(),'mean_word_length_mean_de':d.mean_word_length_de.mean(),
           'paired_rmse_bootstrap':bootstrap,'diagnostics':diagnostics,
           'sources':{'metadata_english':'https://www.kaggle.com/datasets/miguelcorraljr/ted-ultimate-dataset',
                      'parallel_transcripts':'https://www.kaggle.com/datasets/db189ab19e7dfeda/ted-talks-transcripts-parallel-corpus'},
           'feature_note':'Unicode word tokens retain internal apostrophes; character lengths count letters only. Sentence segmentation is punctuation-based. MATTR uses a 50-token rolling window. Subject pronouns I/ich and we/wir are counted, including common English contractions. No rare-word or terminology dictionary was used.',
           'limitations':['German translations are from a December 2022 corpus, later than the May 2020 view snapshot.',
               'Parallel corpus contains aligned excerpts rather than guaranteed complete raw transcripts; English coverage filters applied.',
               'German metrics are proxy measurements, not audience-specific exposure.',
               'Topic and speaker fame confounding remains; estimates are not causal.',
               'No automatic outlier removal or selection for significance.']}
    (OUT/'analysis_details.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False))
    feature_cols=[c for c in d if c.endswith(('_en','_de')) and not c.startswith('transcript')]
    savecols=['talk_id','title','speaker_1','views','published_date','duration','event_type','topics',
              'en_length_ratio','en_ngram_coverage','parallel_pairs','exact_anchor_pairs']+feature_cols
    d['split']=np.where(d.index.isin(test),'test','train')
    d[savecols+['split']].to_csv(OUT/'paired_features.csv',index=False)
    pd.DataFrame({'talk_id':d.talk_id.iloc[test].to_numpy(),'actual_log_views':yt,
                  **{n:p for n,p in preds.items()}}).to_csv(OUT/'heldout_predictions.csv',index=False)
    # Publication-quality static figure; no web framework required.
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    fig,ax=plt.subplots(1,2,figsize=(11.8,4.5),layout='constrained')
    cols=['#9BA3AF','#3173AD','#DA8A35','#5C9473']
    ax[0].barh(metrics.model,metrics.test_r2,color=cols)
    ax[0].set_xlabel('Held-out R² for log(1 + views)');ax[0].set_title('Same talks, same held-out speakers')
    ax[0].invert_yaxis();ax[0].axvline(0,color='#666',lw=.8)
    for j,r in metrics.iterrows():ax[0].text(r.test_r2+.004,j,f'{r.test_r2:.3f}',va='center')
    ax[0].set_xlim(min(-.02,metrics.test_r2.min()-.03),max(.1,metrics.test_r2.max()+.07))
    ax[1].scatter(d.mean_word_length_en,d.mean_word_length_de,s=8,alpha=.22,color='#3173AD',rasterized=True)
    ax[1].set(xlabel='Mean English word length (letters)',ylabel='Mean German word length (letters)',
              title=f'Word-length correlation: r = {word_corr.statistic:.2f}')
    fig.suptitle(f'TED: English vs German text features · {len(d):,} paired talks',fontsize=14)
    fig.savefig(OUT/'language_comparison.png',dpi=180);plt.close(fig)
    print(metrics.round(4).to_string(index=False))
    print('WORD CORRELATION',word_corr)
    print('PRIMARY COEFFICIENTS',coef.loc[primary].round(5).to_string(index=False))
    print('AUDIT',json.dumps(audit,ensure_ascii=False))

if __name__=='__main__':
    main()
