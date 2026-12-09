"""Package the exploratory screen and reproduce all predictions in a notebook."""
import ast
import base64
import contextlib
import html
import io
import json
import zipfile
from pathlib import Path

from screen_regressions import ROOT, OUT
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nbformat as nbf
import pandas as pd

protocol=json.loads((OUT/'protocol.json').read_text())
metrics=pd.read_csv(OUT/'comparison.csv')
full=metrics[metrics.specification=='full'].sort_values('cv_oof_r2',ascending=False)
coefficients=pd.read_csv(OUT/'coefficients.csv')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11})
fig,ax=plt.subplots(figsize=(10.5,4.7),layout='constrained')
y=list(range(len(full)))
ax.barh([j-.16 for j in y],full.cv_oof_r2,height=.28,color='#3976AD',label='Кросс-валидация внутри обучения')
ax.barh([j+.16 for j in y],full.test_r2,height=.28,color='#DB8C39',label='Отложенные группы')
ax.set_yticks(y,full.dataset_ru);ax.invert_yaxis();ax.axvline(0,color='#687280',lw=.8)
ax.set(xlabel='R² для выбранной зависимой переменной',title='Пять обсуждавшихся датасетов: расширенные OLS-модели',xlim=(-.06,1.0))
for j,(_,r) in enumerate(full.iterrows()):
    ax.text(r.cv_oof_r2+.012,j-.16,f'{r.cv_oof_r2:.3f}',va='center',fontsize=10)
    ax.text(r.test_r2+.012,j+.16,f'{r.test_r2:.3f}',va='center',fontsize=10)
ax.legend(loc='lower right',frameon=False)
fig.savefig(OUT/'comparison.png',dpi=180);plt.close(fig)
img=base64.b64encode((OUT/'comparison.png').read_bytes()).decode()
table=full[['dataset_ru','target','n','n_test','cv_oof_r2','test_r2','test_rmse']].copy()
table.columns=['Датасет','Зависимая переменная','N','N проверки','R² CV','R² проверка','RMSE проверки']
hyp=full[['dataset','dataset_ru','hypothesis_joint_p_hc3','hypothesis_joint_p_cluster','hypothesis_p_holm_5_cluster']].copy()
hyp['Гипотеза']=hyp.dataset.map({s['key']:s['hypothesis'] for s in protocol['datasets']})
hyp=hyp[['dataset_ru','Гипотеза','hypothesis_joint_p_hc3','hypothesis_joint_p_cluster','hypothesis_p_holm_5_cluster']]
hyp.columns=['Датасет','Исследовательская гипотеза','p, HC3','p, кластерные ошибки','p, Холм (5 проверок)']
sections=[]
for s in protocol['datasets']:
    key=s['key']; part=metrics[metrics.dataset==key][['specification','n','n_train','n_test','parameters','train_r2','cv_oof_r2','test_r2','test_rmse']]
    co=coefficients[(coefficients.dataset==key)&coefficients.is_hypothesis_term][['term','coef_original_scale','p_hc3','p_group_cluster']]
    sections.append(f'''<h2>{html.escape(s['name'])}</h2>
<p><a href="{s['source']}">Источник на Kaggle</a>. Исходных строк: {s['raw_n']:,}; в модели: {s['n']:,}; групп: {s['group_count']:,}.</p>
<p><b>Вопрос:</b> {html.escape(s['hypothesis'])}</p>
<p><b>Базовые признаки:</b> {html.escape(', '.join(s['basic_num']+s['basic_cat']))}.<br><b>Дополнительно:</b> {html.escape(', '.join(s['extra_num']+s['extra_cat']))}.</p>
<p>{html.escape(s['exclusions'])}</p><p>{html.escape(s['group_note'])}</p>
{part.to_html(index=False,float_format=lambda x:f'{x:.4f}',border=0)}
<p><b>Ограничение:</b> {html.escape(s['limitation'])}</p>
{co.to_html(index=False,float_format=lambda x:f'{x:.5g}',border=0)}''')
diag=full[['dataset_ru','full_sample_r2','bp_p','reset_p']].copy()
diag.columns=['Датасет','R² всей выборки','p Кёнкера–Бройша–Пагана','p RESET (HC3)']
page=f'''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Сравнение датасетов для проекта по регрессии</title>
<style>body{{font:16px/1.6 system-ui,sans-serif;color:#202936;max-width:1160px;margin:40px auto;padding:0 24px}}h1{{font-size:30px;line-height:1.2}}h2{{margin-top:35px;font-size:23px}}p{{max-width:1050px}}table{{border-collapse:collapse;width:100%;font-size:12px;margin:16px 0}}td,th{{border-bottom:1px solid #dfe5ec;padding:9px;text-align:right}}td:first-child,th:first-child,td:nth-child(2){{text-align:left}}th{{background:#edf3f8}}.lead{{background:#f2f6fa;padding:14px 18px;border-left:4px solid #3976AD;font-size:18px}}.small{{font-size:13px;color:#596777}}img{{width:100%;height:auto}}a{{color:#245e91}}code{{background:#f1f3f5;padding:2px 4px}}@media print{{body{{font-size:11px;margin:8px}}table{{font-size:9px}}h2{{break-after:avoid}}}}</style>
<h1>Пять обсуждавшихся датасетов: пробные регрессии</h1>
<p class="lead">По качеству вне обучения выделяются LEGO (R² ≈ 0,84), виски (≈0,69–0,71) и настольные игры (≈0,44). У кофе результат нестабилен, у шоколада прогноз на новых компаниях практически не лучше константы. Высокая объясняющая способность не подтверждает автоматически предложенную необычную гипотезу.</p>
<p class="small">8 декабря 2026 года. Разведочный анализ для выбора проекта. Результаты не являются подтверждающим исследованием или доказательством причинности.</p>
<h2>Сопоставимое оценивание</h2>
<p>Для каждого набора заранее заданы зависимая переменная, базовые признаки и расширение модели. Используется обычный МНК с числовыми преобразованиями и категориальными переменными. Отложена одна пятая <b>групп</b>, поэтому доля отложенных строк может отличаться от 20%. Seed 20261208. Между обучением и проверкой не пересекаются группы производителей, тем, компаний, ферм или дизайнеров — в зависимости от набора. Группировка виски и игр приближённая, подробности ниже.</p>
<p>Пять частей GroupKFold внутри обучения дают объединённый R² вне своей части. Пропуски числовых признаков заполняются медианой с индикаторами пропуска. Категории с частотой менее 15 объединяются, затем кодируются индикаторами. Все параметры обработки определяются только внутри обучающих частей. Нет подборов по проверочному R², удаления остатков ради результата, рангов вместо исходного рейтинга или объяснения итоговой оценки её арифметическими составляющими.</p>
{table.to_html(index=False,float_format=lambda x:f'{x:.4f}',border=0)}
<img src="data:image/png;base64,{img}" alt="Сравнение R² вне обучения">
<p>R² относится к разным зависимым переменным: к логарифму цены для LEGO/виски и к исходным оценкам для остальных. Это доля объяснённого разброса выбранного результата, не процент точности. RMSE разных шкал нельзя напрямую сравнивать. Высокий R² цены в значительной мере объясняется размером набора или выдержкой напитка, а не оригинальностью гипотезы.</p>
<h2>Проверка содержательных гипотез</h2>
<p>Гипотезы заданы до просмотра оценок. Для кофе тестируется точное различие наклонов высоты между Washed / Wet и Natural / Dry; для остальных — указанный коэффициент/взаимодействие. Оценивание для этой таблицы выполнено отдельно на всей подготовленной выборке. Показаны HC3, ошибки с кластеризацией по группе и поправка Холма на пять гипотез. Поправка не охватывает весь процесс поиска темы и будущих спецификаций.</p>
{hyp.to_html(index=False,float_format=lambda x:f'{x:.4g}',border=0)}
<p>Ни одна из пяти гипотез не достигает уровня 5% после данной поправки с кластерными ошибками. Это не означает отсутствия связи вообще. Например, цена виски хорошо связана с выдержкой и оценкой, но различие возрастной связи при разных оценках установлено слабее. Нулевой результат допустим для проекта, если вопрос сформулирован заранее и ограничения разобраны корректно.</p>
{''.join(sections)}
<h2>Диагностика</h2>
{diag.to_html(index=False,float_format=lambda x:f'{x:.5g}',border=0)}
<p>HC3 учитывает гетероскедастичность, кластерные ошибки дополнительно учитывают зависимость внутри групп. Для LEGO, виски и настольных игр RESET отвергает текущую функциональную форму, поэтому высокий R² не делает спецификацию окончательной. Неотвержение RESET у других наборов также не доказывает правильность модели. Детальные коэффициенты и интервалы сохранены в coefficients.csv и отдельных текстовых сводках.</p>
<h2>Выбор для дальнейшей работы</h2>
<p><b>LEGO:</b> самый сильный прогноз, понятный сюжет, но надо разработать вопрос глубже очевидной связи цены с числом деталей и проверить пропуски минифигурок/влияние упаковки. <b>Виски:</b> хорошая объясняющая способность небольшой модели; полезно уточнить производителей, объёмы бутылок и состав подвыборки с выдержкой. <b>Настольные игры:</b> устойчивый результат для рейтинга, однако сложность — субъективная оценка аудитории того же сайта. <b>Кофе и шоколад:</b> в текущих простых постановках слабее как кандидаты на проект с хорошим прогнозом.</p>
<p>Воспроизводимый notebook работает на подготовленных CSV из этого архива. Он заново обучает модели и проверяет совпадение R². Первичные очистки, выборки и источники описаны здесь и в protocol.json. Выбор лучшего набора по уже просмотренным метрикам нужно явно назвать разведочным этапом.</p></html>'''
(OUT/'report.html').write_text(page,encoding='utf-8')

nb=nbf.v4.new_notebook()
nb.metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3'}}
cells=[]
def md(s):cells.append(nbf.v4.new_markdown_cell(s))
def code(s):cells.append(nbf.v4.new_code_cell(s))
md('''# Сравнение пяти датасетов: OLS-регрессии
Распакуйте архив целиком и запустите notebook из этой папки.

Зависимости: pandas, numpy, scikit-learn, statsmodels. Подготовленные CSV содержат одну строку на объект, исходные признаки/преобразования, группу и фиксированное разбиение. Очистка и источники описаны в report.html и protocol.json. Это разведочный этап выбора проекта, не подтверждение гипотез.

Проверочные группы не используются при заполнении пропусков, стандартизации и объединении редких категорий. Строки в таблицах не означают независимость внутри производителя/фермы/темы.''')
code('''from pathlib import Path
import json, warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.stats.multitest import multipletests
BASE=Path('.')
protocol=json.loads((BASE/'protocol.json').read_text())
expected=pd.read_csv(BASE/'comparison.csv')
print([(s['name'],s['n']) for s in protocol['datasets']])''')
source=(ROOT/'screen_regressions.py').read_text();tree=ast.parse(source)
pipeline_source=next(ast.get_source_segment(source,node) for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='pipeline')
code(pipeline_source)
md('## Обучение и честное сравнение\nРазбиение фиксировано в CSV. Доля test — около 20% групп, не обязательно строк. Для каждого набора сначала оценивается базовая, затем расширенная модель. Все модели — МНК.')
code('''rows=[]
prepared={}
for setup in protocol['datasets']:
    key=setup['key']; d=pd.read_csv(BASE/f'{key}_prepared.csv')
    prepared[key]=d
    assert d.item_id.is_unique
    train=np.flatnonzero(d.split=='train');test=np.flatnonzero(d.split=='test')
    assert not set(d.group.iloc[train])&set(d.group.iloc[test])
    specs={'basic':(setup['basic_num'],setup['basic_cat']),
           'full':(setup['basic_num']+setup['extra_num'],setup['basic_cat']+setup['extra_cat'])}
    for spec,(num,cat) in specs.items():
        for c in cat:d[c]=d[c].astype(object).where(d[c].notna(),np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',UserWarning)
            model=pipeline(num,cat).fit(d.iloc[train],d.target.iloc[train])
            pred=model.predict(d.iloc[test])
        cvpred=np.zeros(len(train))
        for a,b in GroupKFold(5).split(d.iloc[train],groups=d.group.iloc[train]):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',UserWarning)
                foldmodel=pipeline(num,cat).fit(d.iloc[train[a]],d.target.iloc[train[a]])
                cvpred[b]=foldmodel.predict(d.iloc[train[b]])
        rows.append({'dataset':key,'specification':spec,'n':len(d),
                     'test_r2':r2_score(d.target.iloc[test],pred),
                     'test_rmse':np.sqrt(mean_squared_error(d.target.iloc[test],pred)),
                     'cv_oof_r2':r2_score(d.target.iloc[train],cvpred)})
results=pd.DataFrame(rows)
check=results.merge(expected,on=['dataset','specification'],suffixes=('_new','_saved'))
assert np.allclose(check.test_r2_new,check.test_r2_saved,atol=1e-8)
assert np.allclose(check.cv_oof_r2_new,check.cv_oof_r2_saved,atol=1e-8)
print(results.round(5).to_string(index=False))''')
md('## Отдельная исследовательская проверка гипотез\nНиже — оценки на всей подготовленной выборке. Стандартные ошибки учитывают гетероскедастичность и зависимость внутри группы. У кофе проверяется различие наклонов высоты между мытой и сухой обработкой, а не просто совместная значимость двух взаимодействий. Поправка Холма — на пять гипотез.')
code('''tests=[]
for setup in protocol['datasets']:
    key=setup['key']; d=prepared[key]
    num=setup['basic_num']+setup['extra_num'];cat=setup['basic_cat']+setup['extra_cat']
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',UserWarning)
        model=pipeline(num,cat).fit(d,d.target)
    prep=model.named_steps['prepare'];X=prep.transform(d);names=prep.get_feature_names_out().tolist()
    varying=np.std(X,axis=0)>1e-12;X=X[:,varying];names=[n for n,k in zip(names,varying) if k]
    Z=sm.add_constant(X,has_constant='add');names=['const']+names
    ordinary=sm.OLS(d.target,Z).fit()
    robust=ordinary.get_robustcov_results(cov_type='HC3')
    clustered=ordinary.get_robustcov_results(cov_type='cluster',groups=d.group)
    selected=[names.index('num__'+f) for f in setup['hypothesis_features']]
    if key=='coffee':
        numeric=prep.named_transformers_['num']
        scales=dict(zip(numeric.named_steps['impute'].get_feature_names_out(num),numeric.named_steps['scale'].scale_))
        R=np.zeros((1,len(names)))
        for f,sign in [('washed_x_altitude',1),('natural_x_altitude',-1)]:
            R[0,names.index('num__'+f)]=sign/scales[f]
    else:R=np.eye(len(names))[selected]
    tests.append({'dataset':key,'p_HC3':float(robust.wald_test(R,scalar=True).pvalue),
                  'p_cluster':float(clustered.wald_test(R,scalar=True).pvalue)})
tests=pd.DataFrame(tests)
tests['p_Holm_5']=multipletests(tests.p_cluster,method='holm')[1]
assert np.allclose(tests.p_cluster,expected[expected.specification=='full'].hypothesis_joint_p_cluster,atol=1e-8)
print(tests.round(5).to_string(index=False))''')
md('''## Как использовать результаты
- Сравнивайте R² вне обучения, а не только на обучающей выборке.
- У LEGO и виски прогнозируется **логарифм цены**, у остальных — исходный рейтинг. RMSE разных шкал напрямую не сравнивается.
- Высокая объясняющая способность не доказывает причинность и не подтверждает автоматически интересующее взаимодействие.
- Гипотезы после просмотра нескольких наборов остаются разведочными. После выбора темы зафиксируйте основной вопрос и спецификацию.
- Для LEGO, виски и настольных игр RESET отвергает текущую функциональную форму. Нужна дальнейшая работа, даже при хорошем R².
- Все данные, источники, фильтры, коэффициенты и диагностические результаты находятся в соседних файлах архива.''')
nb.cells=cells
namespace={};count=0
with contextlib.chdir(OUT):
    for cell in nb.cells:
        if cell.cell_type=='code':
            count+=1;capture=io.StringIO()
            with contextlib.redirect_stdout(capture):exec(compile(cell.source,'notebook','exec'),namespace)
            cell.execution_count=count
            cell.outputs=[nbf.v4.new_output('stream',name='stdout',text=capture.getvalue())] if capture.getvalue() else []
nbf.write(nb,OUT/'compare_regressions.ipynb')
bundle=OUT.parent/'dataset_screen_bundle.zip'
with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(OUT.iterdir()):
        if f.is_file():z.write(f,f.name)
print('Executed notebook cells:',count)
print('Archive bytes:',bundle.stat().st_size)
