"""Prespecified sample-quality checks using the original train/test assignment."""
import ast
import json
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import r2_score, mean_squared_error

from analyze_ted import FEATURES, fit_design, OUT

d=pd.read_csv(OUT/'paired_features.csv')
a=json.loads((OUT/'analysis_details.json').read_text())
d['published_date']=pd.to_datetime(d.published_date)
d['log_age']=np.log1p((pd.Timestamp(a['snapshot'])-d.published_date).dt.days)
d['log_age_centered_squared']=(d.log_age-np.log(365*5))**2
d['log_duration']=np.log(d.duration)
d['log_views']=np.log1p(d.views)
rows=[]
for sample, mask in [('coverage_at_least_98pct',d.en_ngram_coverage>=.98),
                     ('live_TED_and_TEDx_only',d.event_type.isin(['TED','TEDx']))]:
    s=d[mask].reset_index(drop=True)
    train=np.flatnonzero(s.split=='train');test=np.flatnonzero(s.split=='test')
    controls=s[['log_age','log_age_centered_squared','log_duration']].copy()
    for typ in ['TED-Ed','TEDx','Other']:
        controls['event_'+typ]=(s.event_type==typ).astype(float)
    topics=s.topics.map(ast.literal_eval)
    for t in a['top_topics']:
        controls['topic_'+t]=topics.map(lambda ts:float(t in ts))
    controls=controls.loc[:,controls.iloc[train].nunique()>1]
    for name in ['Controls','English','German']:
        lang={'English':'en','German':'de'}.get(name)
        X=controls if lang is None else pd.concat([controls,s[[f+'_'+lang for f in FEATURES]]],axis=1)
        m,p,_,_=fit_design(X,s.log_views,train,test)
        rows.append({'sample':sample,'model':name,'n':len(s),'n_train':len(train),'n_test':len(test),
                     'test_r2':r2_score(s.log_views.iloc[test],p),
                     'test_rmse_log':np.sqrt(mean_squared_error(s.log_views.iloc[test],p))})
out=pd.DataFrame(rows);out.to_csv(OUT/'sample_sensitivity.csv',index=False)
print(out.round(5).to_string(index=False))
