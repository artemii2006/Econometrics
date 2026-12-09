"""Reproducible exploratory OLS analysis; run from the project root.
Dependencies: numpy pandas scipy statsmodels patsy scikit-learn matplotlib.
"""
from pathlib import Path
import os, json, zipfile, shutil, html
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/powerlifting_regression'
OUT.mkdir(parents=True, exist_ok=True)
os.environ['MPLCONFIGDIR'] = str(OUT / '.mplconfig')
os.environ['XDG_CACHE_HOME'] = str(OUT / '.cache')
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.metrics import r2_score, mean_absolute_error
from patsy import build_design_matrices
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

z = zipfile.ZipFile(ROOT / 'work/self_contained_search/powerlifting.zip')
raw = pd.read_csv(z.open('openpowerlifting.csv'))
meets = pd.read_csv(z.open('meets.csv'))
d = raw.merge(meets[['MeetID','Date','Federation','MeetCountry']], on='MeetID', validate='many_to_one')
d['source_row'] = np.arange(len(d))
d['Date'] = pd.to_datetime(d.Date)
audit = {'raw_rows':len(raw), 'exact_duplicate_rows':int(raw.duplicated().sum()),
         'source':'https://www.kaggle.com/datasets/dansbecker/powerlifting-database',
         'definition':'https://openpowerlifting.gitlab.io/opl-csv/bulk-csv-docs.html'}
d = d[(d.Date.dt.year == 2017) & (d.Equipment == 'Raw')].copy()
audit.update(raw_2017_rows=len(d), missing_age_2017=int(d.Age.isna().sum()))
d = d[d.Age.between(18,70) & d.BodyweightKg.between(30,250)
      & (d.BestBenchKg > 0) & (d.BestSquatKg > 0) & (d.BestDeadliftKg > 0)].copy()
audit['eligible_rows'] = len(d)
conflicts = d.groupby(['Name','Sex','MeetID'])[['Age','BodyweightKg','BestBenchKg']].nunique().gt(1).any(axis=1)
bad_keys = set(conflicts[conflicts].index)
bad_people = {(a,b) for a,b,c in bad_keys}
audit['conflicting_person_meet_groups'] = len(bad_keys)
# The rule does not select the strongest performance. Ties use source order.
d = d.sort_values(['Date','MeetID','source_row']).drop_duplicates(['Name','Sex'], keep='last').copy()
d['ambiguous_person'] = [(a,b) in bad_people for a,b in zip(d.Name,d.Sex)]
d['y'] = np.log(d.BestBenchKg)
d['lw'] = np.log(d.BodyweightKg / 90)
d['a'] = (d.Age - 30) / 10
for k in (2,3): d[f'a{k}'] = d.a ** k
# Sparse federations are pooled by counts alone, without inspecting outcomes.
counts = d.Federation.value_counts()
d['Fed'] = d.Federation.where(d.Federation.map(counts) >= 100, 'Other')
d = d.reset_index(drop=True)
audit.update(n=len(d), meets=int(d.MeetID.nunique()), sex=d.Sex.value_counts().to_dict(),
             ambiguous_people=int(d.ambiguous_person.sum()),
             approximate_age_rows=int((d.Age % 1 != 0).sum()),
             federations=d.Federation.value_counts().to_dict())
assert not d.duplicated(['Name','Sex']).any()
assert not d[['y','lw','a','Fed','Sex']].isna().any().any()
d.to_csv(OUT/'analysis_sample.csv',index=False)
(OUT/'data_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2))

forms = {
 'sex_only': 'y ~ C(Sex)',
 'mass_sex': 'y ~ C(Sex)*lw + C(Fed)',
 'age_additive': 'y ~ C(Sex)*(lw+a+a2) + C(Fed)',
 'age_weight': 'y ~ C(Sex)*(lw+a+a2) + C(Fed) + a:lw + a2:lw',
 'nonlinear_mass_only': 'y ~ C(Sex)*(lw+I(lw**2)) + C(Fed)',
 'nonlinear_mass_age': 'y ~ C(Sex)*(lw+I(lw**2)+a+a2) + C(Fed)',
 'nonlinear_mass_age_weight': 'y ~ C(Sex)*(lw+I(lw**2)+a+a2) + C(Fed) + a:lw+a2:lw',
 'sex_specific_age_weight': 'y ~ C(Sex)*(lw+I(lw**2)+a+a2+a:lw+a2:lw) + C(Fed)',
}
train, test = next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=20261208).split(d,groups=d.MeetID))
assert not set(d.iloc[train].MeetID) & set(d.iloc[test].MeetID)
d['split'] = 'development'; d.loc[test,'split'] = 'holdout'
d[['Name','Sex','MeetID','split']].to_csv(OUT/'split.csv',index=False)
cv = list(GroupKFold(n_splits=5).split(d.iloc[train],groups=d.iloc[train].MeetID))
fits = {}; rows=[]
def clustered_reset(fit,groups):
    # RESET with squared fitted values, clustered exactly as coefficient tests.
    extra=np.asarray(fit.fittedvalues)**2
    X=np.column_stack([fit.model.exog,extra])
    if np.linalg.matrix_rank(X)==np.linalg.matrix_rank(fit.model.exog): return float('nan')
    augmented=sm.OLS(fit.model.endog,X).fit(cov_type='cluster',cov_kwds={'groups':groups},use_t=True)
    R=np.zeros((1,X.shape[1]));R[0,-1]=1
    return float(augmented.wald_test(R,use_f=True,scalar=True).pvalue)
for name,formula in forms.items():
    model = smf.ols(formula,d)
    fit = model.fit(cov_type='cluster',cov_kwds={'groups':d.MeetID},use_t=True)
    fits[name] = fit
    X,y = np.asarray(model.exog),np.asarray(model.endog)
    pred_cv = np.zeros(len(train)); cv_scores=[]
    for tri,vai in cv:
        tr,va = train[tri],train[vai]
        coef = np.linalg.lstsq(X[tr],y[tr],rcond=None)[0]
        pred_cv[vai] = X[va]@coef
        cv_scores.append(r2_score(y[va],pred_cv[vai]))
    coef = np.linalg.lstsq(X[train],y[train],rcond=None)[0]
    pred = X[test]@coef
    smear = np.mean(np.exp(y[train]-X[train]@coef))
    predkg = np.exp(pred)*smear
    bp = het_breuschpagan(fit.resid,fit.model.exog)
    reset = linear_reset(fit,power=2,use_f=True,cov_type='HC3')
    rows.append(dict(model=name,n=len(d),p=X.shape[1],r2=fit.rsquared,adj_r2=fit.rsquared_adj,
        dev_cv_r2_log=r2_score(y[train],pred_cv),dev_fold_mean_r2_log=np.mean(cv_scores),
        dev_fold_sd_r2_log=np.std(cv_scores,ddof=1),test_n=len(test),train_n=len(train),
        test_r2_log=r2_score(y[test],pred),test_r2_kg=r2_score(np.exp(y[test]),predkg),
        test_mae_kg=mean_absolute_error(np.exp(y[test]),predkg),bp_koenker_p=bp[1],reset_hc3_p=float(reset.pvalue),
        reset_cluster_p=clustered_reset(fit,d.MeetID)))
    pd.DataFrame({'term':fit.params.index,'coefficient':fit.params.values,
        'cluster_se':fit.bse.values,'p_cluster':fit.pvalues.values,
        'ci_low':fit.conf_int()[0].values,'ci_high':fit.conf_int()[1].values}).to_csv(OUT/f'coefficients_{name}.csv',index=False)
    (OUT/f'summary_{name}.txt').write_text(fit.summary().as_text())
    if name == 'sex_specific_age_weight':
        pd.DataFrame({'observed_kg':np.exp(y[test]),'predicted_kg':predkg,'observed_log':y[test],'predicted_log':pred}).to_csv(OUT/'holdout_predictions.csv',index=False)
metrics=pd.DataFrame(rows);metrics.to_csv(OUT/'model_metrics.csv',index=False)

def interaction_test(fit, terms):
    names = list(fit.params.index)
    R = np.zeros((len(terms),len(names)))
    for i,term in enumerate(terms): R[i,names.index(term)] = 1
    w = fit.wald_test(R,use_f=True,scalar=True)
    return {'terms':terms,'F':float(w.statistic),'p':float(w.pvalue),'df_num':float(w.df_num),'df_denom':float(w.df_denom)}

main = fits['age_weight']
tests = {'primary_joint':interaction_test(main,['a:lw','a2:lw'])}
tests['nonlinear_mass_age_weight_joint'] = interaction_test(fits['nonlinear_mass_age_weight'],['a:lw','a2:lw'])
tests['age_joint_after_nonlinear_mass'] = interaction_test(fits['nonlinear_mass_age'],['a','a2','C(Sex)[T.M]:a','C(Sex)[T.M]:a2'])
tests['sex_specific_joint'] = interaction_test(fits['sex_specific_age_weight'],['a:lw','a2:lw','C(Sex)[T.M]:a:lw','C(Sex)[T.M]:a2:lw'])
tests['sex_difference_interactions'] = interaction_test(fits['sex_specific_age_weight'],['C(Sex)[T.M]:a:lw','C(Sex)[T.M]:a2:lw'])
# Sensitivities are labelled exploratory, not additional independent confirmations.
variants = {
 'simple_original': (d, 'y ~ C(Sex)+lw+a+a2+C(Fed)+a:lw'),
 'men': (d[d.Sex=='M'],'y ~ lw+a+a2+C(Fed)+a:lw+a2:lw'),
 'women': (d[d.Sex=='F'],'y ~ lw+a+a2+C(Fed)+a:lw+a2:lw'),
 'no_conflicting_id': (d[~d.ambiguous_person],forms['age_weight']),
 'age_20_50': (d[d.Age.between(20,50)],forms['age_weight']),
 'exact_age_only': (d[d.Age % 1 == 0],forms['age_weight']),
 'cubic_age': (d,'y ~ C(Sex)*(lw+a+a2+a3)+C(Fed)+a:lw+a2:lw+a3:lw'),
 'nonlinear_weight': (d,forms['age_weight']+' + I(lw**2) + C(Sex):I(lw**2)'),
 'spline_age_weight': (d,'y ~ C(Sex)*(lw+bs(Age, df=5, degree=3, lower_bound=18, upper_bound=70))+C(Fed)+bs(Age, df=5, degree=3, lower_bound=18, upper_bound=70):lw'),
}
sens_fits = {}
for name,(sub,formula) in variants.items():
    f = smf.ols(formula,sub).fit(cov_type='cluster',cov_kwds={'groups':sub.MeetID},use_t=True)
    sens_fits[name] = f
    terms = [v for v in f.params.index if (v.endswith(':lw') and v!='C(Sex)[T.M]:lw')]
    tests[name] = dict(n=len(sub),r2=f.rsquared,**interaction_test(f,terms))
    if name in ('cubic_age','nonlinear_weight','spline_age_weight'):
        tests[name]['reset_hc3_p'] = float(linear_reset(f,power=2,use_f=True,cov_type='HC3').pvalue)
        tests[name]['reset_cluster_p'] = clustered_reset(f,d.MeetID)
        # Same holdout and development folds as the main model.
        X,y=f.model.exog,f.model.endog
        coef=np.linalg.lstsq(X[train],y[train],rcond=None)[0]
        tests[name]['test_r2_log']=r2_score(y[test],X[test]@coef)
        pred_cv=np.zeros(len(train))
        for tri,vai in cv:
            coef=np.linalg.lstsq(X[train[tri]],y[train[tri]],rcond=None)[0]
            pred_cv[vai]=X[train[vai]]@coef
        tests[name]['dev_cv_r2_log']=r2_score(y[train],pred_cv)

# Conditional differences on the log scale, exponentiated as ratios of geometric means.
def design(fit, age,weight,sex='M'):
    r=pd.DataFrame({'Age':[age],'a':[(age-30)/10],'a2':[((age-30)/10)**2],
                    'a3':[((age-30)/10)**3],'lw':[np.log(weight/90)],'Sex':[sex],'Fed':['USAPL']})
    return np.asarray(build_design_matrices([fit.model.data.design_info],r)[0])[0]
effects=[]
for sex in ['M','F']:
    for weight in [60,90,120]:
        for lo,hi in [(20,30),(30,40),(40,50)]:
            contrast=design(main,hi,weight,sex)-design(main,lo,weight,sex)
            c=float(contrast@main.params);se=np.sqrt(contrast@main.cov_params()@contrast)
            crit=t.ppf(.975,d.MeetID.nunique()-1)
            effects.append(dict(sex=sex,weight=weight,age_from=lo,age_to=hi,
                 percent=100*np.expm1(c),ci_low=100*np.expm1(c-crit*se),ci_high=100*np.expm1(c+crit*se)))
pd.DataFrame(effects).to_csv(OUT/'age_contrasts.csv',index=False)

peaks=[]
for sex in ['M','F']:
    for weight in [60,90,120]:
        lw=np.log(weight/90);names=list(main.params.index)
        v1=np.zeros(len(names));v2=v1.copy()
        v1[names.index('a')]=1;v1[names.index('a:lw')]=lw
        v2[names.index('a2')]=1;v2[names.index('a2:lw')]=lw
        if sex=='M':
            v1[names.index('C(Sex)[T.M]:a')]=1;v2[names.index('C(Sex)[T.M]:a2')]=1
        b1=float(v1@main.params);b2=float(v2@main.params)
        peak=30-5*b1/b2
        grad=-5*v1/b2+5*b1*v2/(b2*b2)
        se=np.sqrt(grad@main.cov_params()@grad)
        peaks.append(dict(sex=sex,weight=weight,age_peak=peak,ci_low=peak-crit*se,ci_high=peak+crit*se,concave=b2<0))
pd.DataFrame(peaks).to_csv(OUT/'quadratic_peaks.csv',index=False)

# Repeat critical robustness checks after allowing curvature in body mass.
for name in ['men','women','no_conflicting_id','age_20_50','exact_age_only']:
    sub,formula=variants[name]
    formula += ' + I(lw**2)'
    if sub.Sex.nunique()>1: formula += ' + C(Sex):I(lw**2)'
    f=smf.ols(formula,sub).fit(cov_type='cluster',cov_kwds={'groups':sub.MeetID},use_t=True)
    tests['nonlinear_mass_'+name] = dict(n=len(sub),r2=f.rsquared,**interaction_test(f,['a:lw','a2:lw']))
    sens_fits['nonlinear_mass_'+name]=f
    if name in ['men','women']:
        # Within-sex prediction quality on the same held-out meets.
        subtrain=sub[sub.index.isin(train)];subtest=sub[sub.index.isin(test)]
        X=f.model.exog;y=f.model.endog
        tr=np.flatnonzero(sub.index.isin(train));te=np.flatnonzero(sub.index.isin(test))
        coef=np.linalg.lstsq(X[tr],y[tr],rcond=None)[0]
        pred=X[te]@coef
        smear=np.mean(np.exp(y[tr]-X[tr]@coef))
        tests['nonlinear_mass_'+name].update(test_n=len(te),test_r2_log=r2_score(y[te],pred),
                 test_mae_kg=mean_absolute_error(np.exp(y[te]),np.exp(pred)*smear),
                 reset_cluster_p=clustered_reset(f,sub.MeetID))

for sex in ['M','F']:
    for label,mask in [('exact_age',d.Age % 1==0),('age_20_50',d.Age.between(20,50))]:
        sub=d[(d.Sex==sex)&mask]
        f=smf.ols('y ~ lw+I(lw**2)+a+a2+C(Fed)+a:lw+a2:lw',sub).fit(cov_type='cluster',cov_kwds={'groups':sub.MeetID},use_t=True)
        tests[f'{sex}_{label}_nonlinear_mass'] = dict(n=len(sub),**interaction_test(f,['a:lw','a2:lw']))

sex_specific_effects=[]
for sex,weights,label in [('M',[75,100,125],'men'),('F',[50,65,80],'women')]:
    f=sens_fits['nonlinear_mass_'+label]
    for weight in weights:
        for lo,hi in [(20,30),(30,40),(40,50)]:
            cvec=design(f,hi,weight,sex)-design(f,lo,weight,sex)
            c=float(cvec@f.params);se=np.sqrt(cvec@f.cov_params()@cvec)
            sex_specific_effects.append(dict(sex=sex,weight=weight,age_from=lo,age_to=hi,percent=100*np.expm1(c),ci_low=100*np.expm1(c-crit*se),ci_high=100*np.expm1(c+crit*se)))
pd.DataFrame(sex_specific_effects).to_csv(OUT/'age_contrasts_by_sex.csv',index=False)

female_fit=sens_fits['nonlinear_mass_women'];names=list(female_fit.params.index)
female_peaks=[];peak_gradients=[]
for weight in [50,65,80]:
    lw=np.log(weight/90);v1=np.zeros(len(names));v2=v1.copy()
    v1[names.index('a')]=1;v1[names.index('a:lw')]=lw
    v2[names.index('a2')]=1;v2[names.index('a2:lw')]=lw
    b1=float(v1@female_fit.params);b2=float(v2@female_fit.params)
    peak=30-5*b1/b2;grad=-5*v1/b2+5*b1*v2/(b2*b2)
    se=np.sqrt(grad@female_fit.cov_params()@grad);peak_gradients.append(grad)
    female_peaks.append(dict(weight=weight,age_peak=peak,ci_low=peak-crit*se,ci_high=peak+crit*se))
pd.DataFrame(female_peaks).to_csv(OUT/'women_conditional_peaks.csv',index=False)
diff=female_peaks[0]['age_peak']-female_peaks[-1]['age_peak'];grad=peak_gradients[0]-peak_gradients[-1]
se=np.sqrt(grad@female_fit.cov_params()@grad)
tests['women_peak_difference_50_vs_80kg']={'years':diff,'ci_low':diff-crit*se,'ci_high':diff+crit*se,'method':'delta, conditional on quadratic age form'}

preferred=fits['nonlinear_mass_age_weight']
corrected_effects=[]
for sex in ['M','F']:
    for weight in [60,90,120]:
        for lo,hi in [(20,30),(30,40),(40,50)]:
            contrast=design(preferred,hi,weight,sex)-design(preferred,lo,weight,sex)
            c=float(contrast@preferred.params);se=np.sqrt(contrast@preferred.cov_params()@contrast)
            corrected_effects.append(dict(sex=sex,weight=weight,age_from=lo,age_to=hi,percent=100*np.expm1(c),
                                          ci_low=100*np.expm1(c-crit*se),ci_high=100*np.expm1(c+crit*se)))
pd.DataFrame(corrected_effects).to_csv(OUT/'age_contrasts_nonlinear_mass.csv',index=False)

vifs=[]
for i,name in enumerate(main.params.index):
    if name=='Intercept' or name.startswith('C(Fed)'): continue
    vifs.append({'term':name,'VIF':variance_inflation_factor(main.model.exog,i)})
pd.DataFrame(vifs).to_csv(OUT/'vif.csv',index=False)
(OUT/'hypothesis_tests.json').write_text(json.dumps(tests,ensure_ascii=False,indent=2))

fig,axes=plt.subplots(1,3,figsize=(15,4.4))
ages=np.linspace(18,65,150)
for idx,(sex,label,weights) in enumerate([('M','men',[75,100,125]),('F','women',[50,65,80])]):
    fit=sens_fits['nonlinear_mass_'+label]
    for weight,color in zip(weights,['#227c9d','#17a398','#c35b32']):
        X=np.array([design(fit,a,weight,sex) for a in ages])
        reference=design(fit,30,weight,sex);C=X-reference
        mu=C@fit.params; se=np.sqrt(np.einsum('ij,jk,ik->i',C,fit.cov_params(),C))
        axes[idx].plot(ages,100*np.expm1(mu),label=f'{weight} kg',color=color)
        axes[idx].fill_between(ages,100*np.expm1(mu-1.96*se),100*np.expm1(mu+1.96*se),alpha=.12,color=color)
for ax,title in zip(axes[:2],['Men: nonlinear mass model','Women: nonlinear mass model']):
    ax.set(title=title,xlabel='Age',ylabel='Difference from age 30, %');ax.axhline(0,color='gray',lw=.7);ax.legend();ax.grid(alpha=.2)
hp=pd.read_csv(OUT/'holdout_predictions.csv')
axes[2].hexbin(hp.observed_kg,hp.predicted_kg,gridsize=35,mincnt=1,cmap='Blues')
axes[2].plot([15,280],[15,280],color='#c35b32',lw=1)
axes[2].set(title='Held-out meets',xlabel='Observed bench, kg',ylabel='Predicted bench, kg')
fig.tight_layout();fig.savefig(OUT/'regression_charts.png',dpi=180);plt.close(fig)

notes='''<p>Исследовательская проверка на старой фиксированной версии Kaggle, а не на текущем полном архиве.</p>
<p>Единица наблюдения: последнее подходящее выступление сочетания «имя + пол» в 2017 году; Raw, возраст 18–70, масса 30–250 кг, положительные результаты во всех трёх упражнениях. При совпадении даты используется MeetID, затем порядок строк исходного файла. Это не отбор лучшего результата. Тёзки и варианты написания имени не разрешены автоматически.</p>
<p>Зависимая переменная: ln(BestBenchKg). a=(возраст−30)/10; lw=ln(масса/90). Федерация — категориальный контроль; категории с менее 100 наблюдениями объединены в Other. Пол взаимодействует с массой и возрастной кривой. Приседание, тяга, Total и Wilks не входят в регрессоры.</p>
<p>Основная гипотеза: одновременно a:lw=0 и a²:lw=0 (две степени свободы). Ошибки кластеризованы по соревнованию MeetID, с поправкой на число кластеров и t/F распределениями. Групповая отложенная выборка — 20% соревнований, seed 20261208. Пять групповых CV-блоков только внутри оставшейся обучающей части. Разбиения одинаковы для всех моделей. Итоговые коэффициенты оценены на всём срезе; метрики holdout получены без обучения на holdout. Общий словарь категорий построен без использования Y.</p>
<p>Основные R² относятся к логарифму результата; отдельно приведён R² в килограммах. Для перевода в кг используется поправка Дюана, оцененная только по обучающим остаткам. Это простая общая поправка; при гетероскедастичности она может оставлять условное смещение.</p>
<p>Koenker–Breusch–Pagan и RESET являются диагностикой; кластерные ошибки не исправляют неверную функциональную форму. Для RESET приведены HC3 и кластерный вариант с квадратом предсказанного значения. Koenker–Breusch–Pagan не учитывает зависимость внутри соревнования; его p-value следует считать ориентиром. Проверки устойчивости — дополнительные исследовательские спецификации, без поправки на поиск среди спецификаций.</p>
<p>Пики квадратичной модели и интервалы по дельта-методу условны на её форму. При отклонении RESET нельзя выдавать точный возраст пика за надёжный физиологический результат. Кривые показывают поперечные различия спортсменов, а не индивидуальное старение. Не наблюдаются тренировочный стаж, отбор на соревнования, приём препаратов и травмы. Возраст с .5 приблизителен. Полнота возраста различается между федерациями. Внутри заявленного среза пропусков используемых признаков нет.</p>'''
conclusion='''<h2>Что получилось</h2><p>Объединённая выборка даёт R² около 0.80 для логарифма результата на отложенных соревнованиях. Но уже один пол даёт около 0.72: высокий общий R² не означает, что возраст и масса объясняют почти всё внутри каждой группы.</p>
<p>В простой модели общее взаимодействие возраста и массы значимо. После добавления квадрата логарифма массы p=0.124 для совместного теста двух общих взаимодействий. Однако ограничение общих взаимодействий для двух полов слишком жёсткое: различия по полу значимы (p≈0.00104). В модели с отдельными взаимодействиями по полу совместный тест четырёх взаимодействий даёт p≈0.00274. По отдельным регрессиям: мужчины p≈0.466, женщины p≈0.000631. Для женщин результат сохраняется в срезе 20–50 лет и при исключении приблизительного возраста. Это свидетельство различий возрастной зависимости по массе прежде всего среди женщин, а не универсальный вывод о физиологическом пике. Сравнение моделей и подгрупп носит исследовательский характер.</p>'''
sections=[f'<h1>Пауэрлифтинг: результат в жиме, возраст и масса тела</h1>{conclusion}{notes}',
 '<h2>Аудит данных</h2><pre>'+html.escape(json.dumps(audit,ensure_ascii=False,indent=2))+'</pre>',
 '<h2>Качество объяснения и прогноза</h2>'+metrics.round(6).to_html(index=False),
 '<h2>Гипотезы и устойчивость</h2><pre>'+html.escape(json.dumps(tests,ensure_ascii=False,indent=2))+'</pre>',
 '<h2>Коэффициенты основной модели</h2>'+pd.read_csv(OUT/'coefficients_age_weight.csv').round(6).to_html(index=False),
 '<h2>Различия по возрасту, %</h2>'+pd.DataFrame(effects).round(2).to_html(index=False),
 '<h2>Различия по возрасту после добавления квадрата логарифма массы</h2>'+pd.DataFrame(corrected_effects).round(2).to_html(index=False),
 '<h2>Отдельные регрессии по полу: возрастные контрасты</h2>'+pd.DataFrame(sex_specific_effects).round(2).to_html(index=False),
 '<h2>Женщины: условные пики отдельной квадратичной модели</h2>'+pd.DataFrame(female_peaks).round(2).to_html(index=False),
 '<h2>Условные пики квадратичной кривой</h2>'+pd.DataFrame(peaks).round(2).to_html(index=False),
 '<h2>Графики</h2><img src="regression_charts.png" style="width:100%">',
 '<p>Источники: <a href="https://www.kaggle.com/datasets/dansbecker/powerlifting-database">фиксированная версия Kaggle</a>; <a href="https://openpowerlifting.gitlab.io/opl-csv/bulk-csv-docs.html">документация OpenPowerlifting</a>.</p>']
(OUT/'report.html').write_text('<!doctype html><html lang="ru"><meta charset="utf-8"><title>Пауэрлифтинг — регрессия</title><style>body{font:16px/1.5 system-ui;max-width:1300px;margin:40px auto;padding:0 24px;color:#1c2936}table{border-collapse:collapse;font-size:13px}td,th{padding:7px;border:1px solid #ddd}pre{white-space:pre-wrap;background:#f3f5f7;padding:15px}</style>'+''.join(sections)+'</html>')
shutil.copy2(__file__,OUT/'analyze.py')
print('AUDIT',json.dumps(audit,ensure_ascii=False))
print('METRICS\n',metrics.to_string(index=False))
print('TESTS\n',json.dumps(tests,indent=2))
print('AGE CONTRASTS\n',pd.DataFrame(effects).round(3).to_string(index=False))
print('PEAKS\n',pd.DataFrame(peaks).round(3).to_string(index=False))
