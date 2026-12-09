"""Exploratory word-level ELP OLS. Run from the root of the supplied bundle."""
from pathlib import Path
import os,json,hashlib,html,shutil,importlib.metadata as md
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/elp_regression';OUT.mkdir(parents=True,exist_ok=True)
os.environ['MPLCONFIGDIR']=str(OUT/'.mplconfig');os.environ['XDG_CACHE_HOME']=str(OUT/'.cache')
import numpy as np,pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.diagnostic import het_breuschpagan,linear_reset
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.model_selection import GroupShuffleSplit,GroupKFold
from sklearn.metrics import r2_score,mean_absolute_error
from nltk.stem.snowball import SnowballStemmer
from patsy import build_design_matrices
from scipy.stats import norm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

raw=pd.read_csv(ROOT/'work/elp/elp_official.csv',keep_default_na=False)
for col in raw:
    if col not in ['Word','POS']:raw[col]=pd.to_numeric(raw[col],errors='coerce')
assert len(raw)==40481 and raw.Word.nunique()==40481
stem=SnowballStemmer('english')
raw['family']=raw.Word.str.lower().map(stem.stem)
raw['y']=np.log(raw.I_Mean_RT)
raw['n']=raw.Ortho_N/5
raw['l']=raw.Length-8
raw['f']=np.log10(raw.SUBTLWF.where(raw.SUBTLWF>0))
raw['logn']=np.log1p(raw.Ortho_N)
raw['aoa']=raw.Age_Of_Acquisition-10
raw['conc']=raw.Concreteness_Rating-3
d=raw.dropna(subset=['y','f','Length','Ortho_N']).copy().reset_index(drop=True)
assert np.isfinite(d[['y','f','n','l']]).all().all()
audit={'source':'https://elexicon.wustl.edu/query13/query13.html','download':'2026-12-08',
       'source_sha256':hashlib.sha256((ROOT/'work/elp/elp_official.csv').read_bytes()).hexdigest(),
       'raw_n':len(raw),'raw_columns':list(raw.columns[:19]),'missing':raw.iloc[:,:19].isna().sum().to_dict(),
       'main_n':len(d),'families_main':d.family.nunique(),'no_neighbors_n':int((d.Ortho_N==0).sum()),
       'minimum_positive_frequency':float(d.SUBTLWF.min()),'n_low_obs_under_20':int((d.Obs<20).sum()),
       'n_non_alphabetic':int((~d.Word.str.fullmatch('[A-Za-z]+')).sum()),
       'versions':{x:md.version(x) for x in ['numpy','pandas','scipy','statsmodels','scikit-learn','patsy','matplotlib','nltk']}}
train,test=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=20261208).split(d,groups=d.family))
assert not set(d.iloc[train].family)&set(d.iloc[test].family)
d['split']='development';d.loc[test,'split']='holdout'
audit.update(train_n=len(train),test_n=len(test))
d.to_csv(OUT/'analysis_sample.csv',index=False)
(OUT/'data_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2))
cv=list(GroupKFold(n_splits=5).split(d.iloc[train],groups=d.iloc[train].family))
forms={
 'frequency_only':'y ~ f',
 'linear_additive':'y ~ f+l+n',
 'linear_interaction':'y ~ f+l+n+f:n',
 'quadratic_additive':'y ~ f+I(f**2)+l+I(l**2)+n+I(n**2)+f:l',
 'quadratic_interaction':'y ~ f+I(f**2)+l+I(l**2)+n+I(n**2)+f:l+f:n',
 'flexible_additive':'y ~ bs(f,df=4)*bs(Length,df=4)+bs(n,knots=(1,),lower_bound=0,upper_bound=5)',
 'flexible_interaction':'y ~ bs(f,df=4)*bs(Length,df=4)+bs(n,knots=(1,),lower_bound=0,upper_bound=5)+f:n',
 'flexible_log_neighbor_interaction':'y ~ bs(f,df=4)*bs(Length,df=4)+bs(n,knots=(1,),lower_bound=0,upper_bound=5)+f:logn',
}
fits={};metrics=[];tests={}
def interaction(fit,term='f:n'):
    c=float(fit.params[term]);se=float(fit.bse[term])
    return {'coefficient':c,'se':se,'p':float(fit.pvalues[term]),'ci_low':c-1.96*se,'ci_high':c+1.96*se}
def score_fit(formula,sub,train_idx,test_idx,cv_splits=None):
    model=smf.ols(formula,sub)
    assert np.linalg.matrix_rank(model.exog)==model.exog.shape[1], 'Rank deficient design: '+formula
    assert np.linalg.cond(model.exog)<1e10, 'Ill-conditioned design: '+formula
    fit=model.fit(cov_type='HC3')
    X,y=model.exog,model.endog
    b=np.linalg.lstsq(X[train_idx],y[train_idx],rcond=None)[0]
    pred=X[test_idx]@b
    smear=np.mean(np.exp(y[train_idx]-X[train_idx]@b))
    ms=np.exp(pred)*smear
    met={'n':len(sub),'parameters':X.shape[1],'r2':fit.rsquared,'adj_r2':fit.rsquared_adj,
         'test_n':len(test_idx),'test_r2_log':r2_score(y[test_idx],pred),
         'test_r2_ms':r2_score(np.exp(y[test_idx]),ms),'test_mae_ms':mean_absolute_error(np.exp(y[test_idx]),ms)}
    if cv_splits is not None:
        predcv=np.empty(len(train_idx));fold=[]
        for tr,va in cv_splits:
            b=np.linalg.lstsq(X[train_idx[tr]],y[train_idx[tr]],rcond=None)[0]
            predcv[va]=X[train_idx[va]]@b;fold.append(r2_score(y[train_idx[va]],predcv[va]))
        met['cv_r2_log']=r2_score(y[train_idx],predcv);met['cv_fold_sd']=np.std(fold,ddof=1)
    return fit,met,ms
for name,formula in forms.items():
    fit,met,pred=score_fit(formula,d,train,test,cv)
    fits[name]=fit
    bp=het_breuschpagan(fit.resid,fit.model.exog)
    met.update(model=name,bp_koenker_p=bp[1],reset_hc3_p=float(linear_reset(fit,power=2,use_f=True,cov_type='HC3').pvalue),reset_powers_2_3_hc3_p=float(linear_reset(fit,power=3,use_f=True,cov_type='HC3').pvalue))
    metrics.append(met)
    pd.DataFrame({'term':fit.params.index,'coefficient':fit.params.values,'HC3_se':fit.bse.values,
        'p_HC3':fit.pvalues.values,'ci_low':fit.conf_int()[0].values,'ci_high':fit.conf_int()[1].values}).to_csv(OUT/f'coefficients_{name}.csv',index=False)
    (OUT/f'summary_{name}.txt').write_text(fit.summary().as_text())
    if 'f:n' in fit.params:
        cl=smf.ols(formula,d).fit(cov_type='cluster',cov_kwds={'groups':d.family},use_t=True)
        tests[name]={'HC3':interaction(fit),'approx_family_cluster':interaction(cl)}
    if name=='flexible_interaction':
        pd.DataFrame({'Word':d.iloc[test].Word.values,'observed_ms':d.iloc[test].I_Mean_RT.values,'predicted_ms':pred}).to_csv(OUT/'holdout_predictions.csv',index=False)

# Additional controls are compared only on identical complete-case subsets.
extras={
 'lexical_controls':['NSyll','NMorph','POS'],
 'aoa_controls':['Age_Of_Acquisition','NSyll','NMorph'],
 'aoa_concreteness_controls':['Age_Of_Acquisition','Concreteness_Rating','NSyll','NMorph'],
}
for label,cols in extras.items():
    sub=d.dropna(subset=cols).copy()
    tr=np.flatnonzero(sub['split'].to_numpy()=='development');te=np.flatnonzero(sub['split'].to_numpy()=='holdout')
    extra=' + NSyll+NMorph'
    if 'POS' in cols:
        counts=sub.POS.value_counts();sub['pos_group']=sub.POS.where(sub.POS.map(counts)>=100,'Other');extra+=' + C(pos_group)'
    if 'Age_Of_Acquisition' in cols:extra+=' + aoa+I(aoa**2)'
    if 'Concreteness_Rating' in cols:extra+=' + conc+I(conc**2)'
    for suffix,formula in [('matched_base',forms['flexible_interaction']),('extended',forms['flexible_interaction']+extra)]:
        name=label+'_'+suffix
        f,met,pred=score_fit(formula,sub,tr,te)
        tests[name]={'n':len(sub),'HC3':interaction(f)};fits[name]=f
        met.update(model=name,reset_hc3_p=float(linear_reset(f,power=2,use_f=True,cov_type='HC3').pvalue),reset_powers_2_3_hc3_p=float(linear_reset(f,power=3,use_f=True,cov_type='HC3').pvalue));metrics.append(met)

sensitivities={
 'letters_only':(d[d.Word.str.fullmatch('[A-Za-z]+')],forms['flexible_interaction']),
 'at_least_20_responses':(d[d.Obs>=20],forms['flexible_interaction']),
 'accuracy_at_least_80pct':(d[d.I_Mean_Accuracy>=.8],forms['flexible_interaction']),
 'length_4_8':(d[d.Length.between(4,8)],forms['flexible_interaction']),
 'log_neighbor_count':(d,forms['flexible_additive']+' + f:logn'),
 'standardized_rt':(d,forms['flexible_interaction'].replace('y ~','I_Zscore ~')),
 'spline_6df':(d,'y ~ bs(f,df=6)*bs(Length,df=5)+bs(n,knots=(1,),lower_bound=0,upper_bound=5)+f:n'),
 'raw_rt_ms':(d,forms['flexible_interaction'].replace('y ~','I_Mean_RT ~')),
}
for name,(sub,formula) in sensitivities.items():
    f=smf.ols(formula,sub).fit(cov_type='HC3')
    term='f:logn' if name=='log_neighbor_count' else 'f:n'
    tests[name]={'n':len(sub),'r2':f.rsquared,'HC3':interaction(f,term),
                 'reset_hc3_p':float(linear_reset(f,power=2,use_f=True,cov_type='HC3').pvalue)}
# Frequency source robustness on all words with observed reaction time.
hal=raw.dropna(subset=['y']).copy();hal['f']=np.log10(hal.Freq_HAL+1)
f=smf.ols(forms['flexible_interaction'],hal).fit(cov_type='HC3')
tests['HAL_all_words']={'n':len(hal),'r2':f.rsquared,'HC3':interaction(f),'note':'Different frequency units and coverage; coefficients not directly comparable.'}

main=fits['flexible_interaction']
def design(fit,freq,length,neighbors,aoa=10,conc=3):
    r=pd.DataFrame({'f':[np.log10(freq)],'Length':[length],'l':[length-8],'n':[neighbors/5],
        'aoa':[aoa-10],'conc':[conc-3],'NSyll':[2],'NMorph':[1]})
    return np.asarray(build_design_matrices([fit.model.data.design_info],r)[0])[0]
effects=[]
for name in ['quadratic_interaction','flexible_interaction','aoa_controls_extended','aoa_concreteness_controls_extended']:
    f=fits[name]
    for freq in [.1,1,10,100]:
        C=design(f,freq,5,5)-design(f,freq,5,0)
        b=float(C@f.params);se=np.sqrt(C@f.cov_params()@C)
        effects.append({'model':name,'frequency_per_million':freq,'length':5,'neighbors_from':0,'neighbors_to':5,
                        'percent':100*np.expm1(b),'ci_low':100*np.expm1(b-1.96*se),'ci_high':100*np.expm1(b+1.96*se)})
effects=pd.DataFrame(effects);effects.to_csv(OUT/'neighbor_contrasts.csv',index=False)
# Empirical support for interpreting the plotted contrast.
d['frequency_band']=pd.cut(d.SUBTLWF,[0,.3,3,30,np.inf],labels=['<0.3','0.3-3','3-30','>=30'])
support=d[d.Length.between(4,6)].groupby(['frequency_band',pd.cut(d.Ortho_N,[-1,0,4,25],labels=['0','1-4','5+'])],observed=False).size().unstack(fill_value=0)
support.to_csv(OUT/'neighbor_frequency_support.csv')
vif_fit=fits['quadratic_interaction'];X=vif_fit.model.exog
pd.DataFrame({'term':vif_fit.params.index,'VIF':[variance_inflation_factor(X,i) for i in range(X.shape[1])]}).to_csv(OUT/'vif_quadratic.csv',index=False)
metrics=pd.DataFrame(metrics);metrics.to_csv(OUT/'model_metrics.csv',index=False)
(OUT/'hypothesis_tests.json').write_text(json.dumps(tests,ensure_ascii=False,indent=2))

fig,ax=plt.subplots(1,3,figsize=(15,4.4))
freqs=np.geomspace(.05,100,150)
for name,col,label in [('quadratic_interaction','#c35b32','Quadratic'),('flexible_interaction','#227c9d','Flexible')]:
    f=fits[name];C=np.array([design(f,x,5,5)-design(f,x,5,0) for x in freqs]);mu=C@f.params;se=np.sqrt(np.einsum('ij,jk,ik->i',C,f.cov_params(),C))
    ax[0].plot(freqs,100*np.expm1(mu),color=col,label=label)
    ax[0].fill_between(freqs,100*np.expm1(mu-1.96*se),100*np.expm1(mu+1.96*se),color=col,alpha=.12)
ax[0].set(xscale='log',xlabel='Frequency per million',ylabel='RT difference, %',title='5 vs 0 neighbors; length = 5');ax[0].axhline(0,color='gray',lw=.8);ax[0].legend()
hp=pd.read_csv(OUT/'holdout_predictions.csv');ax[1].hexbin(hp.observed_ms,hp.predicted_ms,gridsize=35,mincnt=1,cmap='Blues');ax[1].plot([400,1600],[400,1600],color='#c35b32',lw=1);ax[1].set(xlabel='Observed mean RT, ms',ylabel='Predicted mean RT, ms',title='Held-out word families')
ax[2].hexbin(main.fittedvalues,main.resid,gridsize=40,mincnt=1,cmap='Blues');ax[2].axhline(0,color='#c35b32',lw=.8);ax[2].set(xlabel='Fitted log RT',ylabel='Residual',title='Residual diagnostic')
fig.tight_layout();fig.savefig(OUT/'regression_charts.png',dpi=180);plt.close(fig)

notes='''<p>Полная выгрузка 40 481 слов из Restricted ELP Lexicon через официальную форму 8 декабря 2026 года. Строки объединены по непересекающимся диапазонам длины и HAL-частоты. Сырые HTML сохранены отдельно; проверены уникальность слов, заголовки таблиц и ожидаемое число строк. Поле Word читается без преобразования слова «null» в пропуск.</p>
<p>Основная выборка: заполненные положительные среднее RT и SUBTLEX-частота. Пропущенная частота не заменяется нулём. y=ln(I_Mean_RT), f=log10(SUBTLWF), n=Ortho_N/5, l=Length−8. RT — среднее время правильных ответов в миллисекундах; Obs — число соответствующих ответов. Ortho_N — число орфографических соседей (замена одной буквы с сохранением позиции); это не OLD20 и не семантическое сходство.</p>
<p>Первоначальные модели линейные/квадратичные; гибкие модели — обычная линейная регрессия по B-сплайн-базисам частоты, длины и числа соседей с взаимодействием базисов частоты и длины. Для соседства узел фиксирован на 5 соседях, поскольку квантильный узел попадает на нулевую границу при большом числе слов без соседей и создаёт вырожденный базис. Включены проверки полного ранга и обусловленности основных матриц. В тестируемой модели добавлено f:n. Такой контроль важен: число соседей связано с длиной, а зависимость RT от частоты нелинейна. Исходная проверяемая гипотеза — коэффициент f:n равен нулю. Дополнительные спецификации являются исследовательскими; поправка на поиск по спецификациям не применялась.</p>
<p>Основные стандартные ошибки HC3 предполагают независимость слов; это приближение, поскольку средние получены с участием пересекающихся наборов испытуемых. Проверка с кластеризацией по приблизительным словообразовательным семействам не устраняет зависимость из-за общих испытуемых. Для строгого учёта этой зависимости нужны данные отдельных ответов и учёт участников и слов.</p>
<p>Snowball stemming используется только для приблизительной группировки семейств, не как истинный лингвистический разбор. 20% семейств отложены (seed 20261208); пять CV-блоков только внутри оставшейся обучающей части. Разбиения одинаковы для всех основных моделей. Для подвыборок с дополнительными признаками сравниваются модели на одних и тех же словах. Словарь и сплайн-базис заданы по X всей выборки без использования Y. Holdout не использован при оценке прогнозирующих коэффициентов; итоговые коэффициенты для интерпретации оценены на всём аналитическом срезе. Оценки по всей выборке и p-value не являются независимой репликацией на holdout.</p>
<p>R² приведён для логарифма RT; дополнительно для миллисекунд после обратного преобразования с общей поправкой Дюана, оцененной по обучающим остаткам. Это простая поправка, не гарантирующая условной несмещённости при гетероскедастичности. Взвешивание по Obs не применяется: целевой объект — среднее слово, а не средний ответ. Точность и RT чтения вслух не включаются в регрессоры; точность используется лишь для отдельной проверки устойчивости, меняющей состав слов.</p>
<p>RESET с HC3 приведён в двух вариантах: квадрат предсказанного значения и совместно квадрат с кубом. Koenker–Breusch–Pagan также является диагностикой. Неотвержение RESET не доказывает правильность модели; HC3 не исправляет неверную форму. Если RESET отвергает и гибкую модель, вывод о стабильном коэффициенте взаимодействия следует ослабить. Число слов не равно числу отдельных экспериментальных ответов. Результаты ассоциативные, не причинные. Варианты регрессии не заменяют независимую проверку новой гипотезы.</p>'''
overview='''<h2>Главные результаты</h2><p>Базовые словесные характеристики объясняют около 54% вариации логарифма среднего RT на отложенных семействах слов. После добавления возраста усвоения, числа слогов и морфем на подвыборке с этими признаками — около 60%. Нельзя приписывать всю разницу дополнительным регрессорам: таблица также содержит сравнение на одинаковой подвыборке.</p><p>Взаимодействие орфографического соседства с частотностью положительно и значимо в линейной, квадратичной и гибкой моделях. Условное преимущество слов с большим числом соседей сильнее для редких слов и слабее для частых. Дополнительная объясняющая способность именно взаимодействия мала; большой N позволяет обнаружить небольшой устойчивый сигнал. Возраст усвоения заметно ослабляет величину различий, но взаимодействие сохраняет значимость. Ни положительный результат, ни формальная значимость не являются доказательством причинности.</p>'''
overview+='''<p><strong>Нерешённая диагностика:</strong> RESET только с квадратом предсказания не отвергает модель с возрастом усвоения (p≈0.174), но совместный тест с квадратом и кубом отвергает её (p≈9.53×10⁻¹¹). Этот же расширенный тест отвергает остальные рассмотренные основные спецификации. Следовательно, модель ещё не следует представлять как окончательно корректную. Коэффициент взаимодействия — устойчивый исследовательский сигнал, а не окончательная оценка структурного эффекта.</p>'''
content=['<h1>ELP: время распознавания, соседство и частотность</h1>',overview,notes,
 '<h2>Аудит данных</h2><pre>'+html.escape(json.dumps(audit,ensure_ascii=False,indent=2))+'</pre>',
 '<h2>Качество объяснения и прогноза</h2>'+metrics.round(6).to_html(index=False),
 '<h2>Гипотезы и устойчивость</h2><pre>'+html.escape(json.dumps(tests,ensure_ascii=False,indent=2))+'</pre>',
 '<h2>Соседство: условные различия в процентах</h2>'+effects.round(3).to_html(index=False),
 '<h2>Поддержка сравнения в данных: слова длиной 4–6 букв</h2>'+support.to_html(),
 '<h2>Графики</h2><img src="regression_charts.png" style="width:100%">',
 '<p>Источники: <a href="https://elexicon.wustl.edu/query13/query13.html">официальная форма ELP</a>; <a href="https://elexicon.wustl.edu/documents/userguide.pdf">публикация с описанием исследования</a>; <a href="https://elexicon.wustl.edu/desc/subtlwf.html">частотность</a>; <a href="https://elexicon.wustl.edu/desc/ortho_n.html">соседство</a>. Данные предназначены для некоммерческих исследований; ограничения использования см. на сайте ELP.</p>']
(OUT/'report.html').write_text('<!doctype html><html lang="ru"><meta charset="utf-8"><title>ELP — регрессия</title><style>body{font:16px/1.5 system-ui;max-width:1300px;margin:40px auto;padding:0 24px;color:#1c2936}table{border-collapse:collapse;font-size:13px}td,th{padding:7px;border:1px solid #ddd}pre{white-space:pre-wrap;background:#f3f5f7;padding:15px}</style>'+''.join(content)+'</html>')
shutil.copy2(__file__,OUT/'analyze.py')
print('AUDIT',json.dumps(audit,ensure_ascii=False));print('METRICS\n',metrics.to_string(index=False));print('TESTS\n',json.dumps(tests,indent=2));print('EFFECTS\n',effects.to_string(index=False))
