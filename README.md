# ЛР №2 — ГА для расписания экзаменов (вариант 19)

Студент группы Б24-507, Мамонов Никита (порядковый номер 16), осенний семестр 2026.
V = 1 + ((17·16 + 7·0 + 26) mod 20) = 19 — расписание экзаменов с конфликтами студентов.

## Установка
Python 3.10+. Зависимости: numpy, matplotlib, python-docx (для отчёта DOCX).
    python -m venv .venv
    .venv\Scripts\activate          # Windows
    # source .venv/bin/activate     # Linux/macOS
    pip install numpy matplotlib python-docx

Важно: пакет называется именно python-docx (не docx).

## Полный пайплайн
    python run_experiments.py --runs 20 --budget 12000 --seed0 1000 --data-seed 20261214
    python selftest.py
    python make_report.py

1. run_experiments.py — серии запусков (~3 мин): 5 конфигураций ГА × 20 запусков,
   случайный допустимый поиск × 20, DSATUR. Все текстовые файлы пишутся в UTF-8.
2. selftest.py — самопроверка (~5 с). Ожидаемо: «ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ: 17/17».
3. make_report.py — сборка results/report.docx (~10–15 с) из фактических результатов;
   при необходимости приводит старые артефакты из cp1251 в UTF-8.

## Быстрая проверка
    python run_experiments.py --runs 2 --configs rep_random
    python -c "import examga; p=examga.Problem(examga.generate_instance()); r=examga.ga_run(p,seed=1001,mode='repair',mutation='random'); print(r['soft'], r['hard'])"
Ожидаемо: 4844 0.

## Параметры
- Данные: seed=20261214; 24 экзамена, 180 студентов (6 планов × 30, 5 экзаменов из 7),
  14 слотов (7 дней × 2), вместимость слота 85, веса близости {16,8,4,2,1} (Carter).
- ГА: pop=60, бюджет=12000 полных оценок (~206 поколений), pc=0.8, pm=1/24,
  турнир k=3, элитизм 2. Seeds запусков: 1000..1019.
- Сравнения: штраф vs ремонт; случайная vs направленная мутация; uniform vs слотовый
  кроссовер. Baselines: DSATUR (дет. и 20 рандомизированных), случайный допустимый поиск.

## Артефакты (results/)
instance.json, config.json, runs.csv, summary.csv, best_run.json, best_schedule.md,
convergence.png, boxplot.png, flowchart.png, report.docx