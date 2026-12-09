"""Create a self-contained results page and an executable analysis notebook."""
import ast
import base64
import contextlib
import html
import io
import json
import shutil
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nbformat as nbf
import pandas as pd

from analyze_ted import OUT, ROOT, FEATURES, LABELS

details=json.loads((OUT/'analysis_details.json').read_text())
metrics=pd.read_csv(OUT/'model_comparison.csv')
coefs=pd.read_csv(OUT/'text_coefficients.csv')
data=pd.read_csv(OUT/'paired_features.csv')
shutil.copyfile(ROOT/'match_audit.json',OUT/'match_audit.json')
names={'Controls':'Только контроли','English':'+ английский текст','German':'+ немецкий текст','English + German':'+ оба языка'}
ru={'mean_word_length':'Средняя длина слова','mean_sentence_length':'Средняя длина предложения',
    'mattr_50':'Разнообразие лексики (MATTR-50)','questions_per_100_words':'Вопросы на 100 слов',
    'numbers_per_100_words':'Числа на 100 слов','i_per_100_words':'«Я» на 100 слов',
    'we_per_100_words':'«Мы» на 100 слов','log_word_count':'Логарифм числа слов'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
fig,ax=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
colors=['#98A2B0','#3677AF','#DC8B34','#60997A']
ax[0].barh([names[x] for x in metrics.model],metrics.test_r2,color=colors)
ax[0].invert_yaxis();ax[0].set_xlim(0,.15)
ax[0].set(xlabel='R² для ln(1 + просмотры)',title='Проверочная выборка: 541 выступление')
for j,r in metrics.iterrows():ax[0].text(r.test_r2+.002,j,f'{r.test_r2:.3f}',va='center')
ax[1].scatter(data.mean_word_length_en,data.mean_word_length_de,s=8,alpha=.22,color=colors[1],rasterized=True)
ax[1].set(xlabel='Длина английского слова, букв',ylabel='Длина немецкого слова, букв',
          title=f"Корреляция средних длин слов: {details['mean_word_length_correlation']:.2f}")
fig.suptitle('TED: английские и немецкие текстовые признаки · 2 740 выступлений',fontsize=14)
fig.savefig(OUT/'language_comparison.png',dpi=180);plt.close(fig)
image64=base64.b64encode((OUT/'language_comparison.png').read_bytes()).decode()
mt=metrics[['model','train_r2','cv_oof_r2','test_r2','test_rmse_log']].copy()
mt['model']=mt.model.map(names)
mt.columns=['Модель','R² обучение','R² кросс-валидация','R² проверка','RMSE проверка (лог.)']
ct=coefs[coefs.model.isin(['English','German'])].copy()
ct['Язык']=ct.model.map({'English':'Английский','German':'Немецкий'})
ct['Признак']=ct.feature.map(lambda f:ru[f[:-3]])
ct=ct[['Язык','Признак','coef_per_sd','ci_low_per_sd','ci_high_per_sd','p_hc3','p_bh_16_primary']]
ct.columns=['Язык','Признак','Коэффициент / 1 SD','95% ДИ: низ','95% ДИ: верх','p (HC3)','q (BH, 16 тестов)']
diag=pd.DataFrame([{k:v for k,v in x.items() if k in ['model','full_sample_r2','bp_koenker_p','reset_hc3_p','joint_text_hc3_p']} for x in details['diagnostics']])
sens=pd.read_csv(OUT/'sample_sensitivity.csv')
boot=details['paired_rmse_bootstrap']
page=f'''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>TED — сравнение английской и немецкой регрессий</title>
<style>body{{font:16px/1.6 system-ui,sans-serif;color:#202936;max-width:1120px;margin:40px auto;padding:0 24px}}h1{{line-height:1.2;font-size:30px}}h2{{margin-top:34px;font-size:22px}}p{{max-width:980px}}table{{border-collapse:collapse;width:100%;font-size:13px;margin:16px 0}}th,td{{padding:9px 10px;text-align:right;border-bottom:1px solid #dfe5ec}}th:first-child,td:first-child,td:nth-child(2){{text-align:left}}th{{background:#eef3f8}}.lead{{font-size:18px;border-left:4px solid #3677AF;padding:12px 18px;background:#f4f7fa}}.small{{font-size:13px;color:#536173}}img{{width:100%;height:auto}}code{{background:#f1f3f5;padding:2px 5px}}a{{color:#245e91}}@media print{{body{{margin:10px;font-size:11px}}table{{font-size:9px}}h2{{break-after:avoid}}img{{max-height:300px;object-fit:contain}}}}</style>
<h1>TED: сравнение английских и немецких текстовых признаков</h1>
<p class="lead">По пятичастной кросс-валидации качество английской и немецкой моделей практически одинаково: R² ≈ 0,143. На одной отложенной выборке немецкая модель немного лучше, но общий прогноз просмотров слабый. Особого преимущества немецкой средней длины слова результаты не подтверждают.</p>
<p class="small">Расчёт: 8 декабря 2026 года. Исследовательский анализ; не окончательная спецификация курсового проекта.</p>
<h2>Данные и сравнение</h2>
<p>Метаданные и английские оригиналы: <a href="{details['sources']['metadata_english']}">TED Ultimate Dataset</a>, файл <code>2020-05-01/ted_talks_en.csv</code>: 4 005 выступлений. В этой выгрузке немецкого файла нет. Немецкие переводы добавлены из <a href="{details['sources']['parallel_transcripts']}">TED talks transcripts parallel corpus</a>, версия от 28 декабря 2022 года.</p>
<p>Параллельный корпус не содержит ID выступлений. Привязка выполнена через уникальные дословно совпадающие английские фрагменты длиной не менее шести слов; короткие промежутки присоединялись только между двумя якорями одного выступления. Исключён один некорректный блок. После сопоставления: 2 829 выступлений; после фильтров: 2 740. Условия: исходный язык английский, не менее десяти точных якорей, отношение объёмов английских текстов от 0,85 до 1,15 и покрытие исходных английских 5-грамм не менее 85%. Медианное покрытие — около 99,2%. Дополнительно проверена выборка с покрытием ≥98%.</p>
<p>Зависимая переменная: <code>ln(1 + views)</code>. Обучение — 2 199 выступлений; проверка — 541. Разбиение по основному спикеру, без пересечения спикеров между обучением и проверкой, seed 20261208. Пять частей кросс-валидации построены только внутри обучающей выборки, также по спикерам. Одинаковая выборка и разбиение для обоих языков. Кросс-валидационный R² рассчитан по объединённым прогнозам вне своей части.</p>
<p>Восемь признаков для каждого языка: средняя длина слова в буквах, средняя длина предложения, MATTR-50, количество вопросов, чисел, местоимений «я» и «мы» на 100 слов, логарифм числа слов. MATTR-50 — средняя доля уникальных слов в движущемся окне из 50 слов. Местоимения включают распространённые английские сокращения. Предложения выделяются по пунктуации; это приближение, не синтаксический разбор. Длина слова не является прямой мерой терминологии.</p>
<p>Контроли одинаковы: логарифм дней с публикации и его центрированный квадрат, логарифм длительности, тип события и 15 частых тематических меток, выбранных по обучающей выборке. Признаки стандартизируются только по обучению при прогнозировании. Комментарии, количество переводов и связанные видео не включены. Контроль известности спикера отсутствует.</p>
<h2>Качество прогноза</h2>{mt.to_html(index=False,float_format=lambda x:f'{x:.4f}',border=0)}
<img src="data:image/png;base64,{image64}" alt="Сравнение моделей и средних длин слов">
<p>Разность RMSE «немецкая − английская» на проверке: {boot['point']:.4f}; 95%-й интервал парного бутстрэпа по спикерам [{boot['ci95'][0]:.4f}; {boot['ci95'][1]:.4f}], 2 000 повторов. В данной разбивке ошибка немецкой модели немного ниже. В пятичастной проверке преимущество не воспроизводится: результаты практически равны. R² относится к логарифму просмотров, не к исходному числу просмотров.</p>
<h2>Текстовые коэффициенты</h2>
<p>Ниже — отдельные исследовательские оценки на всей выборке, а не коэффициенты моделей, обученных только на 2 199 строках. Коэффициенты соответствуют увеличению признака на одно его стандартное отклонение. Доверительные интервалы и p учитывают гетероскедастичность (HC3); q — поправка Бенджамини–Хохберга для 16 текстовых коэффициентов двух основных моделей. В отдельном CSV сохранена также проверка с ошибками, кластеризованными по спикеру.</p>
{ct.to_html(index=False,float_format=lambda x:f'{x:.4g}',border=0)}
<p>Средняя длина слова отрицательно связана с популярностью в обеих моделях, но после поправки на множественные проверки убедительных свидетельств нет. Частота вопросов имеет положительную, а «мы» — отрицательную условную связь в обеих языковых версиях. Эти связи не доказывают, что изменение текста изменит просмотры.</p>
<h2>Диагностика и устойчивость</h2>
{diag.to_html(index=False,float_format=lambda x:f'{x:.4g}',border=0)}
<p>Тест Кёнкера–Бройша–Пагана отвергает гомоскедастичность; поэтому показаны HC3. RESET с квадратом прогнозов и HC3 также отвергает текущую функциональную форму. HC3 не исправляет спецификацию. Отдельная языковая модель имеет VIF около 10 для объёма текста; в объединённой модели VIF объёмов двух переводов превышает 100, поэтому её отдельные коэффициенты не интерпретируются. Совместные тесты текстовых признаков значимы, что совместимо с небольшой добавочной объясняющей способностью и слабым прогнозом.</p>
{sens.to_html(index=False,float_format=lambda x:f'{x:.4f}',border=0)}
<p>В проверках выше сохранено исходное распределение train/test: изменена только допустимая выборка. Они показывают чувствительность сравнения к полноте совпадения текстов и исключению TED-Ed/прочих событий; не использовались для выбора «победившего» языка.</p>
<h2>Ограничения</h2><ul>
<li>Просмотры относятся к выгрузке 2020 года; немецкие тексты получены из более позднего корпуса. Нельзя считать их доказательством влияния доступного в 2020 году перевода.</li>
<li>Это отобранная выборка выступлений с доступными немецкими переводами и достаточным совпадением текстов.</li>
<li>Взгляды аудитории, продвижение, известность спикера и многие особенности содержания не измерены.</li>
<li>Высокая корреляция длин слов между языками подтверждает общность сигнала, но не валидирует показатель сложности идей.</li>
<li>Гипотезы и p-значения здесь исследовательские; модель требует дальнейшего обоснования функциональной формы перед защитой.</li></ul>
<p>В архив включены рассчитанные признаки, воспроизводимый notebook, прогнозы, коэффициенты, диагностика и протокол сопоставления. Полные исходные транскрипты не дублируются.</p></html>'''
(OUT/'report.html').write_text(page,encoding='utf-8')

nb=nbf.v4.new_notebook()
nb.metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3'}}
cells=[]
def md(s):cells.append(nbf.v4.new_markdown_cell(s))
def code(s):cells.append(nbf.v4.new_code_cell(s))
md('''# TED: английские и немецкие текстовые признаки
Распакуйте архив целиком и откройте notebook в той же папке. Зависимости: pandas, numpy, scipy, statsmodels, scikit-learn, matplotlib.

Одна строка — одно выступление. 2 740 пар, исходный язык английский. Прогнозируется **ln(1 + views)**. Немецкие переводы из корпуса 2022 года сопоставлены с метаданными 2020 года: это исследовательский анализ, не прогноз будущего.

Источники: [метаданные](https://www.kaggle.com/datasets/miguelcorraljr/ted-ultimate-dataset), [параллельные тексты](https://www.kaggle.com/datasets/db189ab19e7dfeda/ted-talks-transcripts-parallel-corpus). Метод сопоставления описан в report.html и match_audit.json. Полные тексты не входят в архив; признаки уже рассчитаны.''')
code('''from pathlib import Path
import ast, json, re, html, unicodedata
from collections import Counter
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import GroupKFold
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset

BASE = Path('.')
d = pd.read_csv(BASE / 'paired_features.csv').sort_values('talk_id').reset_index(drop=True)
details = json.loads((BASE / 'analysis_details.json').read_text())
assert d.talk_id.is_unique
assert not set(d.loc[d.split=='train','speaker_1']) & set(d.loc[d.split=='test','speaker_1'])
print('Наблюдения:', len(d)); print(d['split'].value_counts().to_string())''')
md('## Определение признаков\nСледующая функция показывает точный расчёт признаков из текста. В этом notebook обучение использует уже рассчитанные столбцы paired_features.csv. Длинные слова не приравниваются к терминам; словарь редких слов не применялся.')
source=(ROOT/'analyze_ted.py').read_text()
tree=ast.parse(source)
feature_source=next(ast.get_source_segment(source,node) for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='features')
code("WORD = re.compile(r\"[^\\W\\d_]+(?:['’][^\\W\\d_]+)*\", re.UNICODE)\n\n"+feature_source)
code(f'''FEATURES = {FEATURES!r}
d['published_date'] = pd.to_datetime(d.published_date)
d['log_views'] = np.log1p(d.views)
d['log_age'] = np.log1p((pd.Timestamp(details['snapshot']) - d.published_date).dt.days)
d['log_age_centered_squared'] = (d.log_age - np.log(365*5))**2
d['log_duration'] = np.log(d.duration)
train = np.flatnonzero(d.split == 'train')
test = np.flatnonzero(d.split == 'test')
controls = d[['log_age','log_age_centered_squared','log_duration']].copy()
for typ in ['TED-Ed','TEDx','Other']:
    controls['event_'+typ] = (d.event_type == typ).astype(float)
topics = d.topics.map(ast.literal_eval)
for t in details['top_topics']:
    controls['topic_'+t] = topics.map(lambda ts: float(t in ts))
controls = controls.loc[:,controls.iloc[train].nunique()>1]
designs = {{'Controls': controls,
           'English': pd.concat([controls,d[[f+'_en' for f in FEATURES]]],axis=1),
           'German': pd.concat([controls,d[[f+'_de' for f in FEATURES]]],axis=1),
           'English + German': pd.concat([controls,d[[f+'_'+l for l in ['en','de'] for f in FEATURES]]],axis=1)}}
print('Корреляция средней длины слова:', d.mean_word_length_en.corr(d.mean_word_length_de))''')
md('## Одинаковая проверочная выборка\nСтандартизация рассчитывается только по обучению. Разбиение фиксировано до сравнения языков; подбор признаков по проверочным результатам не выполнялся.')
code('''rows=[]
def predict_split(X, y, tr, te):
    mu=X.iloc[tr].mean(); sd=X.iloc[tr].std(ddof=0).replace(0,1)
    a=sm.add_constant((X.iloc[tr]-mu)/sd,has_constant='add')
    b=sm.add_constant((X.iloc[te]-mu)/sd,has_constant='add')
    fit=sm.OLS(y.iloc[tr],a).fit()
    return fit, fit.predict(b)
for name,X in designs.items():
    fit,pred=predict_split(X,d.log_views,train,test)
    rows.append({'model':name,'train_r2':fit.rsquared,
                 'test_r2':r2_score(d.log_views.iloc[test],pred),
                 'test_rmse_log':np.sqrt(mean_squared_error(d.log_views.iloc[test],pred)),
                 'test_mae_log':mean_absolute_error(d.log_views.iloc[test],pred)})
comparison=pd.DataFrame(rows)
expected=pd.read_csv(BASE/'model_comparison.csv')
assert np.allclose(comparison.test_r2,expected.test_r2,atol=1e-9)
print(comparison.round(5).to_string(index=False))''')
md('## Пятичастная проверка внутри обучения\nСпикеры также не пересекаются между частями. Показатель R² ниже рассчитан по объединённым прогнозам вне своей части.')
code('''cvrows=[]
for name,X in designs.items():
    pred=np.zeros(len(train))
    for a,b in GroupKFold(5).split(X.iloc[train],groups=d.speaker_1.iloc[train]):
        _,p=predict_split(X,d.log_views,train[a],train[b]); pred[b]=p
    cvrows.append({'model':name,'cv_oof_r2':r2_score(d.log_views.iloc[train],pred)})
cv=pd.DataFrame(cvrows)
assert np.allclose(cv.cv_oof_r2,expected.cv_oof_r2,atol=1e-9)
print(cv.round(5).to_string(index=False))''')
md('## Исследовательские коэффициенты на всей выборке\nЭто отдельные оценки условных связей, не проверочные прогнозы. Устойчивые ошибки HC3; поправка BH на 16 текстовых коэффициентов двух языковых моделей. Единица изменения — одно стандартное отклонение признака.')
code('''coefrows=[]; diag=[]
for name in ['English','German']:
    X=designs[name]; Z=sm.add_constant((X-X.mean())/X.std(ddof=0).replace(0,1),has_constant='add')
    m=sm.OLS(d.log_views,Z).fit(); r=m.get_robustcov_results(cov_type='HC3')
    for j,c in enumerate(Z):
        if c.endswith(('_en','_de')):
            low,high=r.conf_int()[j]
            coefrows.append({'model':name,'feature':c,'coef_per_sd':r.params[j],
                             'low':low,'high':high,'p_hc3':r.pvalues[j]})
    reset=linear_reset(m,power=2,test_type='fitted',use_f=True,cov_type='HC3')
    diag.append({'model':name,'BP_p':het_breuschpagan(m.resid,m.model.exog)[1],
                 'RESET_p':float(reset.pvalue)})
coefficients=pd.DataFrame(coefrows)
coefficients['q_bh_16']=multipletests(coefficients.p_hc3,method='fdr_bh')[1]
print(coefficients.round(5).to_string(index=False))
print(pd.DataFrame(diag).to_string(index=False))''')
md('''## Интерпретация и ограничения
- Немецкая и английская модели практически равны по пятичастной проверке. Результат одной отложенной выборки не даёт устойчивого преимущества языку.
- Длина слова отрицательно связана с просмотрами в обеих версиях, но связь не выдерживает поправку на 16 проверок.
- Вопросы положительно, «мы» отрицательно связаны с просмотрами. Это условные ассоциации, не эффекты редактирования речи.
- BP и RESET отвергают соответствующие нулевые гипотезы. HC3 учитывает гетероскедастичность, но не исправляет функциональную форму или пропущенные переменные.
- Немецкий перевод мог быть опубликован/отредактирован после измерения просмотров. Отбор по доступности перевода ограничивает обобщение.
- При объединении двух языков возникает сильная коллинеарность, особенно между объёмами текстов. Отдельные коэффициенты объединённой модели не интерпретируются.

Дополнительные результаты: report.html, sample_sensitivity.csv, text_coefficients.csv; бутстрэп разности ошибок — analysis_details.json.''')
nb.cells=cells
# Execute every code cell against the exported features; verify numerical reproducibility.
namespace={}; execution=0
with contextlib.chdir(OUT):
    for cell in nb.cells:
        if cell.cell_type=='code':
            execution+=1; capture=io.StringIO()
            with contextlib.redirect_stdout(capture):
                exec(compile(cell.source,'notebook','exec'),namespace)
            cell.execution_count=execution
            cell.outputs=[nbf.v4.new_output('stream',name='stdout',text=capture.getvalue())] if capture.getvalue() else []
nbf.write(nb,OUT/'ted_en_de_regression.ipynb')
bundle=OUT.parent/'ted_regression_bundle.zip'
with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(OUT.iterdir()):
        if f.is_file(): z.write(f,f.name)
print('Notebook code cells executed:',execution)
print('Bundle:',bundle,'bytes',bundle.stat().st_size)
print('Report:',OUT/'report.html')
