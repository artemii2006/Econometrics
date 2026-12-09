"""Run the maintained compact ELP pipeline from a clone of this repository."""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd

from download_data import ROOT, ensure_sources
from prepare_elp import prepare


def run(relative: str) -> None:
    print(f"\nRunning {relative}", flush=True)
    subprocess.run([sys.executable, str(ROOT / relative)], cwd=ROOT, check=True)


def write_summary(trials: bool) -> None:
    directory = ROOT / "outputs/elp_project"
    directory.mkdir(parents=True, exist_ok=True)
    compact = pd.read_csv(ROOT / "outputs/elp_simple/compact_model_comparison.csv")
    wordfreq = pd.read_csv(ROOT / "outputs/elp_wordfreq/model_comparison.csv")
    audit = json.loads((ROOT / "outputs/elp_wordfreq/data_audit.json").read_text())
    body = [
        "<h1>ELP: текущий пересчёт компактных моделей</h1>",
        "<p>Все числа ниже прочитаны из CSV этого запуска. R² относится к log среднего RT. "
        "Старое разбиение сохраняется; holdout уже использовался ранее. "
        "Сравнение исследовательское, причинные выводы не заявляются.</p>",
        "<h2>Компактные модели</h2>",
        compact.to_html(index=False, float_format=lambda x: f"{x:.6g}"),
        "<h2>Источники частотности на одинаковых словах</h2>",
        wordfreq.to_html(index=False, float_format=lambda x: f"{x:.6g}"),
        "<h2>Покрытие wordfreq</h2><pre>",
        html.escape(json.dumps(audit, ensure_ascii=False, indent=2)),
        "</pre>",
        "<p>Отклонение RESET означает оставшуюся ошибку формы, а не исправляется "
        "одной заменой ковариационной матрицы. Значимость взаимодействия зависит "
        "от спецификации и источника частотности.</p>",
    ]
    if trials:
        body.append("<h2>Проверки по индивидуальным ответам</h2>")
        for stage in ["elp_simple", "elp_wordfreq"]:
            data = json.loads((ROOT / "outputs" / stage / "trial_hypothesis.json").read_text())
            body.extend([f"<h3>{stage}</h3><pre>", html.escape(json.dumps(data, indent=2)), "</pre>"])
    else:
        body.append("<p>Индивидуальные ответы в этом запуске не пересчитывались. "
                    "Для них используйте <code>--trials</code>; сохранённые результаты "
                    "прежних проверок не выдаются за результат нового запуска.</p>")
    header = ('<!doctype html><html lang="ru"><meta charset="utf-8"><title>ELP: пересчёт</title>'
              '<style>body{font:16px/1.5 system-ui;margin:30px}table{border-collapse:collapse;'
              'font-size:12px}td,th{padding:6px;border:1px solid #ddd}pre{white-space:pre-wrap}</style>')
    report = directory / "report.html"
    report.write_text(header + "".join(body) + "</html>", encoding="utf-8")
    print(f"\nResults: {report.relative_to(ROOT)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", action="store_true")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    ensure_sources(trials=args.trials, offline=args.offline)
    prepare()
    run("work/elp_simple/analyze.py")
    run("work/elp_simple/check_pairwise.py")
    run("work/elp_wordfreq/analyze.py")
    if args.trials:
        run("work/elp_refinement/trial_check.py")
        run("work/elp_simple/trial_check.py")
        run("work/elp_wordfreq/trial_check.py")
    write_summary(args.trials)


if __name__ == "__main__":
    main()
