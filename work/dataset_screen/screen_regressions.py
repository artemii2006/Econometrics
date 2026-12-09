"""Exploratory screen of five previously discussed datasets, with grouped holdouts.

Targets and hypotheses are defined before inspecting regression results.
All imputation, scaling, and rare-category pooling are fitted within each training fold.
"""
import os
os.environ.setdefault('MPLCONFIGDIR', str(__import__('pathlib').Path(__file__).parent/'mpl_cache'))
import json
import re
import sqlite3
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
from statsmodels.stats.multitest import multipletests

ROOT=Path(__file__).resolve().parent
OUT=ROOT.parents[1]/'outputs'/'dataset_screen'
OUT.mkdir(parents=True,exist_ok=True)
SEED=20261208

def read_csv(archive,filename=None):
    with zipfile.ZipFile(ROOT/f'{archive}.zip') as z:
        name=filename or next(n for n in z.namelist() if n.endswith('.csv'))
        return pd.read_csv(z.open(name))

def strings(s):
    return s.fillna('').astype(str).str.replace('\u00a0',' ',regex=False).str.strip()

def family(s):
    return re.sub(r'[^a-z0-9]+',' ',str(s).lower()).strip()

def whisky():
    raw=read_csv('whisky');d=raw.copy()
    prices=strings(d.price)
    valid=prices.str.fullmatch(r'\$?\s*\d[\d,]*(?:\.\d+)?')
    d['price_clean']=pd.to_numeric(prices.where(valid).str.replace(r'[$,\s]','',regex=True),errors='coerce')
    age=d.name.str.extract(r'(?i)\b(\d{1,2})\s*[- ]?\s*year\s*[- ]?\s*old\b',expand=False)
    d['age']=pd.to_numeric(age,errors='coerce')
    d['abv']=pd.to_numeric(d.name.str.extract(r'(\d+(?:\.\d+)?)\s*%',expand=False),errors='coerce')
    d['score']=pd.to_numeric(d['review.point'],errors='coerce')
    d=d[(d.price_clean>0)&d.age.between(1,80)&d.score.between(0,100)].copy()
    d['target']=np.log(d.price_clean)
    d['log_age']=np.log(d.age);d['log_age_squared']=d.log_age**2
    d['score_centered']=d.score-90
    d['age_x_score']=d.log_age*d.score_centered
    known=['johnnie walker','bowmore','macallan','ardbeg','balvenie','glenfarclas','glenlivet','glenfiddich',
           'highland park','laphroaig','lagavulin','glenmorangie','glenrothes','springbank','bruichladdich',
           'bunnahabhain','benriach','glen grant','glen ord','clynelish','invergordon','brora','dalmore',
           'ben nevis','blair athol','chivas','dewar','compass box','glendronach','caol ila','kilchoman',
           'talisker','oban','old pulteney','aberlour','aberfeldy','glen scotia','auchentoshan','tobermory',
           'glengoyne','an cnoc','arran','glenglassaugh','tomatin','tullibardine','ardmore','benromach',
           'benrinnes','glenburgie','glenlossie','mortlach','strathisla','strathmill','glenkinchie']
    def group(name):
        text=family(name)
        matches=[k for k in known if k in text]
        if matches:return matches[0]
        text=re.sub(r'\bthe\b','',text).strip()
        return ' '.join(text.split()[:2])
    d['group']=d.name.map(group)
    d['item_id']=d['Unnamed: 0'].astype(str);d['item_name']=d.name
    return dict(key='whisky',name='Виски',data=d,raw_n=len(raw),
        y='ln(цена в долларах)',basic_num=['score'],basic_cat=['category'],
        extra_num=['log_age','log_age_squared','abv','age_x_score'],extra_cat=[],
        hypothesis='Различается ли связь выдержки с ценой при разных экспертных оценках?',
        hypothesis_features=['age_x_score'],
        source='https://www.kaggle.com/datasets/koki25ando/22000-scotch-whisky-reviews',
        group_note='Приближённые группы производителей/дистиллерий по названию; часть имён требует ручной проверки.',
        exclusions='Только положительные однозначно записанные цены и явно указанная выдержка 1–80 лет. Винтаж не приравнивается к выдержке; неоднозначные цены наборов исключены.',
        limitation='Подвыборка с заявленной выдержкой; нет объёма бутылки и тиража. Дегустационный балл не равен объективному качеству. Причинность не устанавливается.')

def lego():
    raw=read_csv('lego');d=raw.copy()
    d=d[(d.Category=='Normal')&(d.USD_MSRP>0)&(d.Pieces>0)&d.Year.between(2000,2023)
        &~d.Theme_Group.isin(['Pre-school','Junior'])].copy()
    d['target']=np.log(d.USD_MSRP);d['log_pieces']=np.log(d.Pieces)
    d['log_pieces_squared']=d.log_pieces**2;d['year_centered']=d.Year-2010
    d['licensed']=(d.Theme_Group=='Licensed').astype(float)
    d['licensed_x_log_pieces']=d.licensed*d.log_pieces
    d['log_minifigures']=np.log1p(d.Minifigures.where(d.Minifigures>=0))
    d['group']=strings(d.Theme).where(strings(d.Theme)!='',d.Set_ID)
    d['item_id']=d.Set_ID.astype(str);d['item_name']=d.Name
    return dict(key='lego',name='LEGO',data=d,raw_n=len(raw),y='ln(начальная розничная цена, USD)',
        basic_num=['log_pieces','year_centered'],basic_cat=[],
        extra_num=['log_pieces_squared','log_minifigures','licensed','licensed_x_log_pieces'],extra_cat=['Packaging'],
        hypothesis='Зависит ли ценовая надбавка категории Licensed от количества деталей?',
        hypothesis_features=['licensed_x_log_pieces'],source='https://www.kaggle.com/datasets/alexracape/lego-sets-and-prices-over-time',
        group_note='Разбиение по теме Theme: наборы одной темы не пересекаются между обучением и проверкой.',
        exclusions='Наборы Normal, 2000–2023, с известной положительной MSRP и количеством деталей. Pre-school и Junior исключены для большей сопоставимости; пропуски числа минифигурок импутируются с индикатором пропуска.',
        limitation='Нет массы и стоимости отдельных деталей. Licensed — категория источника, не исчерпывающая юридическая классификация лицензий. Известная MSRP есть лишь у части каталога.')

def chocolate():
    raw=read_csv('chocolate');d=raw.copy()
    d.columns=['company','bar','ref','year','cocoa','company_country','rating','bean_type','bean_country']
    aliases={'Amsterdam':'Netherlands','Domincan Republic':'Dominican Republic','Eucador':'Ecuador',
             'Niacragua':'Nicaragua','Scotland':'U.K.','Wales':'U.K.','Hawaii':'U.S.A.',
             'Principe':'Sao Tome & Principe','Sao Tome':'Sao Tome & Principe',
             'Trinidad':'Trinidad-Tobago','Tobago':'Trinidad-Tobago','Trinidad, Tobago':'Trinidad-Tobago',
             'Peru(SMartin,Pangoa,nacional)':'Peru'}
    for c in ['company_country','bean_country','bean_type','company']:
        d[c]=strings(d[c]).replace(aliases)
    bad=d.bean_country.str.contains(r',|/|\b(?:Africa|America|Carribean)\b',regex=True)
    bad|=d.bean_country.str.contains('&',regex=False)&d.bean_country.ne('Sao Tome & Principe')
    d['cocoa_pct']=pd.to_numeric(strings(d.cocoa).str.rstrip('%'),errors='coerce')
    d=d[~bad&d.bean_country.ne('')&d.company_country.ne('')&d.cocoa_pct.between(1,100)&d.rating.between(1,5)].copy()
    d['target']=d.rating;d['cocoa_centered']=(d.cocoa_pct-70)/10
    d['cocoa_squared']=d.cocoa_centered**2;d['year_centered']=d.year-2010
    d['local_company']=(d.company_country==d.bean_country).astype(float)
    d['group']=d.company;d['item_id']=d.index.astype(str);d['item_name']=d.company+' — '+d.bar
    d['bean_type']=d.bean_type.replace('',np.nan)
    return dict(key='chocolate',name='Шоколад',data=d,raw_n=len(raw),y='Экспертная оценка плитки (1–5)',
        basic_num=['cocoa_centered','cocoa_squared','year_centered'],basic_cat=['bean_country'],
        extra_num=['local_company'],extra_cat=['company_country','bean_type'],
        hypothesis='Связано ли совпадение страны компании и происхождения какао с оценкой плитки?',
        hypothesis_features=['local_company'],source='https://www.kaggle.com/datasets/rtatman/chocolate-bar-ratings',
        group_note='Разбиение по компании: производители не пересекаются между обучением и проверкой.',
        exclusions='Исключены неопределённые происхождения, смеси стран и крупные регионы. Исправлен небольшой явный список опечаток/вариантов стран. Переменная local относится к местонахождению компании, не подтверждённому месту производства.',
        limitation='Страна компании не обязательно страна производства. Локальных образцов немного; авторские дегустационные предпочтения не представляют всех покупателей.')

def coffee():
    raw=read_csv('coffee','arabica_data_cleaned.csv');d=raw.copy()
    d=d[(d.Acidity>0)&(d.Acidity<=10)&d.altitude_mean_meters.between(0,5000)].copy()
    d['target']=d.Acidity;d['altitude_km']=d.altitude_mean_meters/1000
    d['altitude_squared']=d.altitude_km**2
    d['origin']=strings(d['Country.of.Origin']).replace('',np.nan)
    d['process']=strings(d['Processing.Method']).replace('',np.nan)
    d['variety']=strings(d.Variety).replace('',np.nan)
    d['moisture']=d.Moisture.where(d.Moisture.between(0,1))
    d['washed_x_altitude']=d.altitude_km*d.process.eq('Washed / Wet')
    d['natural_x_altitude']=d.altitude_km*d.process.eq('Natural / Dry')
    farm=strings(d['Farm.Name']);owner=strings(d['Owner.1'])
    d['group']=strings(d['Country.of.Origin'])+'|'+farm.where(farm.ne(''),owner)
    missing=(farm=='')&(owner=='');d.loc[missing,'group']='unknown_'+d.index[missing].astype(str)
    d['item_id']=d['Unnamed: 0'].astype(str);d['item_name']=strings(d['Country.of.Origin'])+' — '+farm
    return dict(key='coffee',name='Кофе',data=d,raw_n=len(raw),y='Экспертная оценка кислотности (0–10)',
        basic_num=['altitude_km','altitude_squared'],basic_cat=['origin'],
        extra_num=['moisture','washed_x_altitude','natural_x_altitude'],extra_cat=['process','variety'],
        hypothesis='Различается ли связь высоты с кислотностью у мытой и сухой обработки?',
        hypothesis_features=['washed_x_altitude','natural_x_altitude'],source='https://www.kaggle.com/datasets/volpatto/coffee-quality-database-from-cqi',
        group_note='Разбиение по ферме внутри страны; при отсутствии фермы используется владелец, затем отдельный ID.',
        exclusions='Только арабика с ненулевой валидной оценкой и высотой 0–5 000 м. Невозможные значения высоты не исправлены догадкой, а исключены. Ни итоговый балл, ни другие сенсорные оценки не используются.',
        limitation='Высота и обработка выбираются неслучайно. Экспертная оценка кислотности не является лабораторным pH и не показывает полезность кофе.')

def boardgames():
    conn=sqlite3.connect(ROOT/'database.sqlite')
    cols=['game.id','game.type','details.name','details.yearpublished','details.playingtime',
          'details.minplayers','details.maxplayers','details.minage','attributes.boardgamedesigner',
          'attributes.boardgamecategory','stats.average','stats.averageweight','stats.usersrated','stats.numweights']
    raw=pd.read_sql_query('SELECT '+','.join('"'+c+'"' for c in cols)+' FROM BoardGames',conn);conn.close()
    d=raw.copy();d.columns=['id','type','name','year','minutes','min_players','max_players','min_age',
                            'designer','genres','rating','complexity','rating_count','complexity_count']
    d=d[(d.type=='boardgame')&d.year.between(1950,2016)&d.rating.between(1,10)
        &d.complexity.between(1,5)&(d.rating_count>=100)&(d.complexity_count>=10)].copy()
    d['target']=d.rating;d['log_minutes']=np.log(d.minutes.where(d.minutes>0))
    d['log_max_players']=np.log1p(d.max_players.where(d.max_players>0))
    d['min_age']=d.min_age.where(d.min_age.between(0,100))
    d['year_centered']=d.year-2000;d['complexity_centered']=d.complexity-2.5
    d['complexity_squared']=d.complexity_centered**2
    d['complexity_x_time']=d.complexity_centered*d.log_minutes
    genre_cols=[]
    for g in ['Economic','Fantasy','Card Game','Wargame','Party Game',"Children's Game",'Abstract Strategy',
              'Deduction','Science Fiction','Fighting','Adventure','Negotiation','Humor','Animals']:
        col='genre_'+re.sub('[^a-z]+','_',g.lower()).strip('_');genre_cols.append(col)
        d[col]=strings(d.genres).map(lambda s:float(g in s.split(',')))
    designer=strings(d.designer).str.split(',').str[0]
    d['group']=designer.where(designer.ne(''),'unknown_'+d.id.astype(str))
    d['item_id']=d.id.astype(str);d['item_name']=d.name
    return dict(key='boardgames',name='Настольные игры',data=d,raw_n=len(raw),y='Средняя оценка пользователей (1–10)',
        basic_num=['log_minutes','min_players','log_max_players','min_age','year_centered']+genre_cols,basic_cat=[],
        extra_num=['complexity_centered','complexity_squared','complexity_x_time'],extra_cat=[],
        hypothesis='Различается ли связь сложности с оценкой у коротких и долгих игр?',
        hypothesis_features=['complexity_x_time'],source='https://www.kaggle.com/datasets/gabrio/board-games-dataset',
        group_note='Разбиение по первому указанному дизайнеру; у соавторов возможны пересечения, это приближение.',
        exclusions='Самостоятельные игры 1950–2016, минимум 100 оценок качества и 10 оценок сложности. Ранг, байесовский рейтинг, стандартное отклонение оценок и популярность не включены как регрессоры.',
        limitation='Сложность и качество оценивает самоотобранная аудитория одного сайта. Это условная связь оценок, а не эксперимент об эффекте сложности.')

def pipeline(num,cat):
    transforms=[]
    if num:transforms.append(('num',Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True)),('scale',StandardScaler())]),num))
    if cat:transforms.append(('cat',Pipeline([('impute',SimpleImputer(strategy='constant',fill_value='Missing')),
        ('encode',OneHotEncoder(handle_unknown='infrequent_if_exist',min_frequency=15,drop='first',sparse_output=False))]),cat))
    return Pipeline([('prepare',ColumnTransformer(transforms)),('ols',LinearRegression())])

def main():
    rows=[];audits=[];coefficients=[];predictions=[]
    for setup in [whisky(),lego(),chocolate(),coffee(),boardgames()]:
        key=setup['key'];d=setup.pop('data').reset_index(drop=True)
        assert d.item_id.is_unique, key
        train,test=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED).split(d,groups=d.group))
        assert not set(d.group.iloc[train])&set(d.group.iloc[test])
        y=d.target
        specs={'basic':(setup['basic_num'],setup['basic_cat']),
               'full':(setup['basic_num']+setup['extra_num'],setup['basic_cat']+setup['extra_cat'])}
        for spec,(num,cat) in specs.items():
            for c in cat:d[c]=d[c].astype(object).where(d[c].notna(),np.nan)
            model=pipeline(num,cat)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',UserWarning)
                model.fit(d.iloc[train],y.iloc[train]);pred=model.predict(d.iloc[test])
            cvpred=np.zeros(len(train));foldscores=[]
            for a,b in GroupKFold(5).split(d.iloc[train],groups=d.group.iloc[train]):
                foldmodel=pipeline(num,cat)
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore',UserWarning)
                    foldmodel.fit(d.iloc[train[a]],y.iloc[train[a]])
                    p=foldmodel.predict(d.iloc[train[b]])
                cvpred[b]=p;foldscores.append(r2_score(y.iloc[train[b]],p))
            row={'dataset':key,'dataset_ru':setup['name'],'specification':spec,'target':setup['y'],
                 'n':len(d),'n_train':len(train),'n_test':len(test),'groups':d.group.nunique(),
                 'test_r2':r2_score(y.iloc[test],pred),'test_rmse':np.sqrt(mean_squared_error(y.iloc[test],pred)),
                 'test_mae':mean_absolute_error(y.iloc[test],pred),
                 'cv_oof_r2':r2_score(y.iloc[train],cvpred),
                 'cv_oof_rmse':np.sqrt(mean_squared_error(y.iloc[train],cvpred)),
                 'cv_fold_r2_min':min(foldscores),'cv_fold_r2_max':max(foldscores),
                 'parameters':len(model.named_steps['ols'].coef_)+1,
                 'train_r2':model.score(d.iloc[train],y.iloc[train])}
            rows.append(row)
            for j,idx in enumerate(test):predictions.append({'dataset':key,'specification':spec,
                'item_id':d.item_id.iloc[idx],'actual_target':y.iloc[idx],'predicted_target':pred[j]})
            if spec=='full':
                full=pipeline(num,cat)
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore',UserWarning);full.fit(d,y)
                X=full.named_steps['prepare'].transform(d)
                names=full.named_steps['prepare'].get_feature_names_out().tolist()
                # Remove constant columns so the intercept is unique.
                varying=np.std(X,axis=0)>1e-12;X=X[:,varying];names=[n for n,k in zip(names,varying) if k]
                Z=sm.add_constant(X,has_constant='add');names=['const']+names
                ordinary=sm.OLS(y,Z).fit()
                robust=ordinary.get_robustcov_results(cov_type='HC3')
                clustered=ordinary.get_robustcov_results(cov_type='cluster',groups=d.group)
                num_pipe=full.named_steps['prepare'].named_transformers_['num']
                num_names=num_pipe.named_steps['impute'].get_feature_names_out(num)
                scales={'num__'+str(n):float(v) for n,v in zip(num_names,num_pipe.named_steps['scale'].scale_)}
                row['full_sample_r2']=ordinary.rsquared
                row['bp_p']=het_breuschpagan(ordinary.resid,Z)[1]
                try:row['reset_p']=float(linear_reset(ordinary,power=2,test_type='fitted',use_f=True,cov_type='HC3').pvalue)
                except Exception:row['reset_p']=None
                selected=[i for i,n in enumerate(names) if any(n=='num__'+f for f in setup['hypothesis_features'])]
                if selected:
                    if key=='coffee':
                        # The stated question compares washed with natural processing,
                        # rather than jointly comparing both with a third category.
                        R=np.zeros((1,len(names)))
                        for feature,sign in [('washed_x_altitude',1),('natural_x_altitude',-1)]:
                            pos=names.index('num__'+feature)
                            R[0,pos]=sign/scales['num__'+feature]
                    else:
                        R=np.eye(len(names))[selected]
                    row['hypothesis_joint_p_hc3']=float(robust.wald_test(R,scalar=True).pvalue)
                    row['hypothesis_joint_p_cluster']=float(clustered.wald_test(R,scalar=True).pvalue)
                    row['hypothesis_estimate_original_units']=(float((R@robust.params).item()) if key=='coffee'
                        else float(robust.params[selected[0]]/scales.get(names[selected[0]],1.)) if len(selected)==1 else None)
                for j,name in enumerate(names):
                    lo,hi=robust.conf_int()[j]
                    coefficients.append({'dataset':key,'term':name,'coef_transformed_scale':robust.params[j],
                        'coef_original_scale':robust.params[j]/scales.get(name,1.),
                        'ci95_low':lo,'ci95_high':hi,'p_hc3':robust.pvalues[j],
                        'p_group_cluster':clustered.pvalues[j],
                        'is_hypothesis_term':j in selected})
                (OUT/f'{key}_ols_hc3.txt').write_text(robust.summary(xname=names).as_text())
        d['split']=np.where(d.index.isin(test),'test','train')
        columns=['item_id','item_name','group','target','split']+list(dict.fromkeys(setup['basic_num']+setup['extra_num']+setup['basic_cat']+setup['extra_cat']))
        d[columns].to_csv(OUT/f'{key}_prepared.csv',index=False)
        setup['n']=len(d);setup['n_train']=len(train);setup['n_test']=len(test)
        setup['group_count']=d.group.nunique();setup['target_sd']=float(y.std())
        audits.append(setup)
        print(key, len(d),'completed',flush=True)
    result=pd.DataFrame(rows)
    primary=result.specification.eq('full')
    result.loc[primary,'hypothesis_p_holm_5_hc3']=multipletests(result.loc[primary,'hypothesis_joint_p_hc3'],method='holm')[1]
    result.loc[primary,'hypothesis_p_holm_5_cluster']=multipletests(result.loc[primary,'hypothesis_joint_p_cluster'],method='holm')[1]
    result.to_csv(OUT/'comparison.csv',index=False)
    pd.DataFrame(coefficients).to_csv(OUT/'coefficients.csv',index=False)
    pd.DataFrame(predictions).to_csv(OUT/'heldout_predictions.csv',index=False)
    (OUT/'protocol.json').write_text(json.dumps({'seed':SEED,'split':'20% groups held out; 5-fold GroupKFold inside training',
        'preprocessing':'Median numeric imputation with missing indicators; categorical pooling min_frequency=15 and one-hot encoding; all fitted within training folds.',
        'inference':'Full-sample exploratory OLS with HC3 plus group-clustered standard errors. p-values do not account for choosing a dataset after screening.',
        'datasets':audits},ensure_ascii=False,indent=2))
    print(result[['dataset_ru','specification','n','n_train','n_test','cv_oof_r2','test_r2','test_rmse','train_r2']].round(4).to_string(index=False))

if __name__=='__main__':main()
