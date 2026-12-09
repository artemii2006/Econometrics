"""Readable audit and executable notebook, without redistributing review prose."""
import os,json,base64,zipfile,contextlib,io
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'mpl_cache'))
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
import nbformat as nbf
OUT=ROOT.parents[1]/'outputs'/'whisky_audit'
d=pd.read_csv(OUT/'cleaned_main.csv');a=json.loads((OUT/'data_audit.json').read_text())
m=pd.read_csv(OUT/'model_comparison.csv');coef=pd.read_csv(OUT/'coefficients.csv')
s=pd.read_csv(OUT/'sensitivity.csv');within=pd.read_csv(OUT/'influence_and_FE_sensitivity.csv')
selection=pd.read_csv(OUT/'selection_comparison.csv')
formula=m.set_index('model').loc['quadratic_age','formula']
fit=smf.ols(formula,d).fit(cov_type='cluster',cov_kwds={'groups':d.producer_group})
grid=pd.DataFrame({'age':np.linspace(3,70,200),'score_c':0.,'abv_c':0.,'category':'Single Malt Scotch'})
grid['age_c']=(grid.age-15)/10
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
fig,ax=plt.subplots(1,2,figsize=(11.6,4.6),layout='constrained')
ax[0].scatter(d.age,d.price_usd,s=10,alpha=.25,color='#3976AD')
ax[0].plot(grid.age,np.exp(fit.predict(grid)),color='#D9862F',lw=2,label='Оценка 90; крепость 46%; Single Malt')
ax[0].set_yscale('log');ax[0].set(xlabel='Выдержка, лет',ylabel='Цена в USD, логарифмическая шкала',title='Возраст и каталожная цена')
ax[0].legend(fontsize=8,frameon=False)
ax[1].scatter(fit.fittedvalues,fit.resid,s=10,alpha=.24,color='#3976AD')
ax[1].axhline(0,color='#687280',lw=1);ax[1].set(xlabel='Прогноз ln(цены)',ylabel='Остаток',title='Остатки квадратичной модели')
fig.suptitle('Аудит виски · 1 201 рецензия · историческая выгрузка 2018 года',fontsize=14)
fig.savefig(OUT/'audit_charts.png',dpi=180);plt.close(fig)
img=base64.b64encode((OUT/'audit_charts.png').read_bytes()).decode()
cols=['model','parameters','cv_r2','cv_rmse_log','test_r2','reset_p']
modeltable=m[cols].rename(columns={'model':'Форма','parameters':'Параметров','cv_r2':'R² CV','cv_rmse_log':'RMSE CV (лог.)','test_r2':'R² проверки','reset_p':'p RESET, HC3'})
summary=d[['price_usd','age','score','abv']].describe().round(2)
facts=[('Исходные рецензии',2247),('Точные дубликаты без ID',2),('Строки с повторяющимися нормализованными названиями',62),
       ('Неоднозначные цены / наборы / цена за литр',6),('Дополнительно извлечённая точная выдержка',19),
       ('Строки с явно указанным объёмом или форматом набора',55),('Допустимые до исключения форматов',1214),
       ('Исключённые форматы среди возрастной подвыборки',13),('Основная выборка',1201),('Группы брендов/дистиллерий',190),
       ('Строки с приблизительной группой по префиксу',160)]
facttable=pd.DataFrame(facts,columns=['Проверка','Результат'])
primarycoef=coef[coef.model=='quadratic_age'][['term','coefficient','ci_low_hc3','ci_high_hc3','p_hc3','p_cluster']]
page=f'''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Подробный аудит датасета виски</title><style>body{{font:16px/1.6 system-ui,sans-serif;color:#202936;max-width:1120px;margin:40px auto;padding:0 24px}}h1{{line-height:1.2;font-size:30px}}h2{{margin-top:34px;font-size:23px}}table{{border-collapse:collapse;width:100%;font-size:12px;margin:16px 0}}td,th{{padding:8px 10px;text-align:right;border-bottom:1px solid #dfe5ec}}th{{background:#edf3f8}}td:first-child,th:first-child{{text-align:left}}.lead{{font-size:18px;border-left:4px solid #3976AD;padding:14px 18px;background:#f3f6fa}}.small{{font-size:13px;color:#596777}}img{{width:100%;height:auto}}a{{color:#245e91}}code{{background:#f1f3f5;padding:2px 4px}}@media print{{body{{font-size:11px;margin:8px}}table{{font-size:9px}}h2{{break-after:avoid}}}}</style>
<h1>Виски: подробный аудит данных и устойчивости регрессии</h1>
<p class="lead">Регрессия сохраняет хорошее качество после исправлений: R² вне обучения около 0,69. Для учебного проекта данные условно пригодны как исторический каталог рецензий. Однако отсутствие полного объёма бутылки и дат рецензий ограничивает экономическую сопоставимость цен. Интерпретировать коэффициенты как причинные эффекты нельзя.</p>
<p class="small">8 декабря 2026 года. Исследовательский аудит; данные не являются текущими ценами 2026 года.</p>
<h2>Происхождение и единица наблюдения</h2>
<p><a href="{a['source']}">2,2k+ Scotch Whisky Reviews на Kaggle</a>; метаданные API указывают обновление 13 июня 2018 года. По <a href="{a['scraper']}">скрипту автора</a>, данные получены с Whisky Advocate. Другое сообщение автора о базе Scotch Whiskies относится к иному набору и не использовано как описание этих 2 247 рецензий.</p>
<p>Одна строка — карточка-рецензия на образец, а не наблюдаемая покупка и не гарантированно уникальный выпуск. Семь столбцов: ID строки, название, категория, экспертный балл, цена, обозначение валюты и описание. Во всех строках валюта обозначена знаком $. Полных столбцов объёма, даты рецензии, даты фиксации цены, автора оценки, тиража и производителя нет. Дата обновления выгрузки не является датой каждой цены. Предположение о случайной выборке рынка не обосновано.</p>
<h2>Обнаруженные проблемы и решения</h2>{facttable.to_html(index=False,border=0)}
<p><b>Цены:</b> шесть записей содержат варианты цены, стоимость набора или цену за литр. Они не преобразованы догадкой в цену бутылки. Например, <code>60,000/set</code> и <code>44/liter</code> исключены. Числовые строки с запятыми корректно разобраны; высокие цены не обрезались по квантилям.</p>
<p><b>Объём:</b> в текстах есть явно указанные 100, 200, 350, 500, 700 мл, литр и другие форматы. У The Dalmore 50 year old за $1 500 описание указывает цену за 100 мл — это нельзя считать обычной сопоставимой бутылкой. Упоминания больших бочек/чанов отделены от объёмов 50–2 000 мл. Все выявленные объёмы/наборы отмечены; для основной модели исключены 13 таких записей из подходящей возрастной подвыборки. Остальные объёмы <b>не подтверждены</b>: отсутствие упоминания не означает 750 мл. Приведение всех цен к цене литра невозможно.</p>
<p><b>Выдержка:</b> добавлены варианты years old, aged … years и year без old. Восстановлены 19 точных значений; Glenglassaugh Aged Over 30 Years не заменён точным возрастом 30. Винтажные даты не превращались в выдержку: год розлива обычно неизвестен. Недостающая выдержка не приравнивается к нулю и не доказывает официальный статус NAS.</p>
<p><b>Крепость:</b> брендовая надпись 100% Islay не является 100% алкоголя. Выбирается единственное правдоподобное обозначение крепости, поддержан формат «57.1 ABV %»; один конфликт двух правдоподобных крепостей отмечен как неоднозначный. Четыре строки с ошибочно извлекаемыми 100% не входили в прежнюю возрастную модель, поэтому сами по себе не искажали ранее показанный R².</p>
<p><b>Повторы:</b> два точных дубликата удалены. Повторяющиеся названия с разными ценами и баллами не объявлены ошибками: это могут быть разные рецензии или выпуски. Выполнена отдельная проверка с одной средней записью на нормализованное название; итоговый R² практически не изменился.</p>
<h2>Группировка производителей</h2>
<p>В основной выборке 190 групп. Приоритет — явная фраза distilled at, затем словарь названий из этих же данных и известных брендов. Названия Longrow/Hazelburn объединены со Springbank, Port Charlotte/Octomore — с Bruichladdich на основании <a href="https://www.springbank.scot/about/process/">описания Springbank</a> и <a href="https://www.bruichladdich.com/pages/faqs">описания Bruichladdich</a>. Это не классификация по компаниям-собственникам.</p>
<p>160 строк остаются сгруппированы по приблизительному префиксу названия. Словарь также не прошёл полную внешнюю проверку для каждого образца. В архиве сохранена карта соответствий с методом распознавания. Отдельная модель только для 1 041 строки с распознанным именем показывает R² проверки 0,606; вывод о наличии предсказуемости сохраняется. Кластерные ошибки используют эти группы, а не подразумевают, что все строки независимы.</p>
<h2>Выборка и отбор по указанной выдержке</h2>{summary.to_html(border=0)}
{selection.to_html(index=False,float_format=lambda x:f'{x:.3f}',border=0)}
<p>Основная выборка: 1 201 рецензия, включая 1 004 Single Malt. Выдержка 3–70 лет; у 83 образцов она не менее 40 лет. В цене диапазон $13–60 000, медиана $120. Баллы 63–97, крепость 40–67,4%. Отбор по доступности выдержки меняет состав выборки: результаты не распространяются автоматически на все продукты без возрастной маркировки.</p>
<h2>Сравнение функциональных форм</h2>
<p>Зависимая переменная <code>ln(price_usd)</code>. Отложены группы, seed 20261208: обучение 972 строки, проверка 229, без пересечения групп. Пять частей кросс-валидации находятся внутри обучения. Все числовые признаки полностью заполнены; медианная подстановка не нужна. Центры: <code>age_c=(age−15)/10</code>, <code>log_age_c=ln(age/15)</code>, <code>score_c=score−90</code>, <code>abv_c=abv−46</code>.</p>
{modeltable.to_html(index=False,float_format=lambda x:f'{x:.5g}',border=0)}
<p>Минимальный RMSE кросс-валидации имеет квадрат логарифма возраста. Но преимущество над обычным квадратичным возрастом мало: R² CV 0,681 против 0,679. Для объяснения на защите <b>обычный квадратичный возраст</b> выглядит удобнее: почти равное качество, понятная интерпретация и RESET не отвергает форму (p=0,214). Это совместное исследовательское решение по диагностике и простоте, не доказательство правильности формы и не заранее зарегистрированный выбор.</p>
<p>Рекомендуемая рабочая спецификация: <code>ln(price) ~ age_c + age_c² + score_c + abv_c + C(category)</code>. R² проверки 0,691; RMSE логарифма 0,496. Проверочный R² линейного возраста 0,692 практически такой же; «логарифм возраста всегда лучше» данными не поддерживается.</p>
<img src="data:image/png;base64,{img}" alt="Возраст, цена и остатки регрессии">
<h2>Коэффициенты и интерпретация</h2>{primarycoef.to_html(index=False,float_format=lambda x:f'{x:.5g}',border=0)}
<p>В квадратичной модели при одинаковых категории, крепости и балле переход с 12 до 18 лет связан с ценой примерно в 1,57 раза выше; кластерный 95%-й интервал около 1,48–1,67. Пять дополнительных баллов связаны примерно с 13% более высокой ценой; один процентный пункт крепости — примерно с 3%. Это условные связи в каталоге, не доказательство «платы за качество» или причинной отдачи от выдержки.</p>
<h2>Устойчивость</h2>{s.to_html(index=False,float_format=lambda x:f'{x:.4f}',border=0)}
<p>Для таблицы выше используется выбранная по CV форма с квадратом логарифма возраста; подвыборки и их разбиения различаются, поэтому изменение R² не является чистым эффектом удаления строк. До 30 лет модель сохраняет R² около 0,616: результат не основан исключительно на очень старых дорогих образцах.</p>
{within.to_html(index=False,float_format=lambda x:f'{x:.5g}',border=0)}
<p>Пять наиболее влиятельных наблюдений исключены только в диагностической проверке, не из основной модели. Для обычного квадратичного возраста отношение цен 12→18 лет практически не меняется: 1,572. Внутри 66 достаточно представленных групп Single Malt (879 строк) оно составляет около 1,54. R² модели с фиксированными эффектами — внутри выборки, а не качество на новых производителях.</p>
<h2>Предпосылки и оставшиеся ограничения</h2>
<p>Для рабочей квадратичной модели тест Кёнкера–Бройша–Пагана даёт p≈1,36×10⁻⁴²: гомоскедастичность отвергается. Поэтому приведены HC3 и кластерные ошибки. VIF у линейного и квадратичного возраста около 4,08 и 3,79; у балла и крепости около 1,18 и 1,13. RESET p=0,214 не доказывает экзогенность или отсутствие пропущенных факторов.</p>
<p>Главные неустранённые ограничения: неизвестные объёмы большинства бутылок, смешение исторических цен без дат, отсутствие тиражей/редкости/авторов рецензий, приблизительные группы, отбор рецензируемых образцов и отбор по указанной выдержке. Балл не равен полной объективной мере качества; предсказательная способность не устанавливает причинность. Глобальный F-тест фиксированных эффектов с кластерной ковариацией не интерпретируется.</p>
<h2>Решение для проекта</h2>
<p><b>Условно пригоден</b> для темы «Связь выдержки, экспертной оценки и цены в историческом каталоге Whisky Advocate». Не подходит без дополнительных данных для строгого вывода о сопоставимой цене литра, текущем рынке или причинном эффекте выдержки. Для более сильной защиты желательно восстановить объёмы и даты хотя бы выбранной однородной подвыборки; из текущего файла сделать это полностью нельзя.</p>
<p>В архиве — построчные решения очистки, исходные названия/цены без полных текстов рецензий, отметки объёма, карта групп, коэффициенты, диагностика, проверки устойчивости и исполняемый notebook. Все статистические выводы остаются исследовательскими после предшествующего выбора датасета.</p></html>'''
(OUT/'report.html').write_text(page,encoding='utf-8')

nb=nbf.v4.new_notebook();nb.metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3'}}
nb.cells=[nbf.v4.new_markdown_cell('''# Аудит виски: воспроизведение моделей
Распакуйте архив целиком и откройте notebook в этой папке. Зависимости: pandas, numpy, statsmodels, scikit-learn.

Одна строка — рецензия на образец. Подготовка и ограничения описаны в report.html и row_audit.csv. Полные тексты рецензий не дублируются. Выгрузка обновлена в 2018 году; дат отдельных рецензий и полного объёма бутылок нет. Интерпретация ассоциативная.

Разбиение фиксировано по группам производителей. Кросс-валидация используется для сравнения форм; отдельная проверка по группам сохраняется.'''),
nbf.v4.new_code_cell('''from pathlib import Path
import json
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_squared_error
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
BASE=Path('.')
d=pd.read_csv(BASE/'cleaned_main.csv');expected=pd.read_csv(BASE/'model_comparison.csv')
assert d.id.is_unique
train=np.flatnonzero(d.split=='train');test=np.flatnonzero(d.split=='test')
assert not set(d.producer_group.iloc[train])&set(d.producer_group.iloc[test])
print('N:',len(d),'train:',len(train),'test:',len(test),'groups:',d.producer_group.nunique())'''),
nbf.v4.new_code_cell('''rows=[]
for _,spec in expected.iterrows():
    fit=smf.ols(spec.formula,d.iloc[train]).fit();p=fit.predict(d.iloc[test]);cv=np.zeros(len(train))
    for a,b in GroupKFold(5).split(d.iloc[train],groups=d.producer_group.iloc[train]):
        model=smf.ols(spec.formula,d.iloc[train[a]]).fit();cv[b]=model.predict(d.iloc[train[b]])
    rows.append({'model':spec.model,'test_r2':r2_score(d.log_price.iloc[test],p),
                 'cv_r2':r2_score(d.log_price.iloc[train],cv),
                 'cv_rmse_log':np.sqrt(mean_squared_error(d.log_price.iloc[train],cv))})
results=pd.DataFrame(rows)
assert np.allclose(results.test_r2,expected.test_r2,atol=1e-9)
assert np.allclose(results.cv_r2,expected.cv_r2,atol=1e-9)
print(results.round(5).to_string(index=False))'''),
nbf.v4.new_markdown_cell('''## Рабочая форма для интерпретации
Минимальный CV RMSE имеет квадрат логарифма возраста, но его преимущество невелико. Обычный квадратичный возраст даёт почти одинаковое качество и менее выраженные свидетельства ошибки формы. Это исследовательский выбор; не подбирайте модель только ради p RESET.'''),
nbf.v4.new_code_cell('''formula=expected.set_index('model').loc['quadratic_age','formula']
ordinary=smf.ols(formula,d).fit()
hc3=smf.ols(formula,d).fit(cov_type='HC3')
cluster=smf.ols(formula,d).fit(cov_type='cluster',cov_kwds={'groups':d.producer_group})
table=pd.DataFrame({'coefficient':hc3.params,'p_HC3':hc3.pvalues,'p_cluster':cluster.pvalues})
print(table.round(5).to_string())
print('BP p:',het_breuschpagan(ordinary.resid,ordinary.model.exog)[1])
print('RESET p:',float(linear_reset(ordinary,power=2,test_type='fitted',use_f=True,cov_type='HC3').pvalue))
ratio=np.exp(.6*cluster.params['age_c'])
print('Условное отношение цен 18/12 лет:',ratio)
assert abs(ratio-1.5717442406546385)<1e-8'''),
nbf.v4.new_code_cell('''print('Отбор по доступности выдержки:')
print(pd.read_csv(BASE/'selection_comparison.csv').round(4).to_string(index=False))
print('Проверки устойчивости:')
print(pd.read_csv(BASE/'sensitivity.csv').round(4).to_string(index=False))
print('Влияние отдельных точек и фиксированные эффекты:')
print(pd.read_csv(BASE/'influence_and_FE_sensitivity.csv').round(4).to_string(index=False))'''),
nbf.v4.new_markdown_cell('''## Ограничения
- Неизвестный объём не приравнивается к 750 мл. Исключение обнаруженных форматов не решает проблему остальных строк.
- Возрастной годовой маркировки и даты рецензий нет у всех записей; винтаж не превращается в выдержку.
- Повторяющееся название не гарантирует один и тот же выпуск. В основной модели удалены только точные дубликаты.
- 160 строк имеют приблизительную группу. Полная внешняя верификация производителей не выполнена.
- HC3 и кластеризация корректируют неопределённость, но не пропущенные факторы и не причинность.
- Исключение влиятельных точек — только проверка, не автоматическая очистка.
- Все модели здесь разведочные после предшествующего выбора датасета.''')]
ns={};count=0
with contextlib.chdir(OUT):
    for cell in nb.cells:
        if cell.cell_type=='code':
            count+=1;cap=io.StringIO()
            with contextlib.redirect_stdout(cap):exec(compile(cell.source,'notebook','exec'),ns)
            cell.execution_count=count;cell.outputs=[nbf.v4.new_output('stream',name='stdout',text=cap.getvalue())]
nbf.write(nb,OUT/'whisky_audit.ipynb')
with zipfile.ZipFile(OUT.parent/'whisky_audit_bundle.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in OUT.iterdir():
        if f.is_file():z.write(f,f.name)
print('Executed notebook cells',count)
