"""selftest.py — самопроверка корректности (ЛР №2, вариант 19).
Запуск: python selftest.py   (после run_experiments.py; базовые проверки работают и без него)
"""
import csv, json, os, sys
from collections import Counter
import numpy as np
import examga

ok_flags, warns = [], []
def check(name, cond, detail=""):
    print(("  OK  " if cond else " FAIL "), name, ("— " + detail if detail else ""))
    ok_flags.append(bool(cond))
def warn(msg):
    print(" WARN ", msg); warns.append(msg)

inst = examga.generate_instance()
prob = examga.Problem(inst)
E, S = prob.E, prob.S
enroll = np.array(inst["enroll"], dtype=np.int64)
enroll_cnt = enroll.sum(axis=0)

# независимые подсчёты: прямым циклом по студентам, без матрицы W
def hard_by_students(s):
    total = 0
    for st in enroll:
        sl = s[st == 1]
        for t in np.unique(sl):
            c = int((sl == t).sum()); total += c * (c - 1) // 2
    return total

def soft_by_students(s):
    w = {1: 16, 2: 8, 3: 4, 4: 2, 5: 1}
    prox = 0
    for st in enroll:
        sl = s[st == 1]
        for a in range(len(sl)):
            for b in range(a + 1, len(sl)):
                prox += w.get(abs(int(sl[a]) - int(sl[b])), 0)
    loads = np.bincount(s, weights=enroll_cnt, minlength=S)
    over = int(np.maximum(0, loads - inst["cap"]).sum())
    return prox + inst["lam_cap"] * over

print("== 1. Масштабы данных по ТЗ ==")
check("событий не менее 20", E >= 20, f"E={E}")
pairs = int((np.triu(prob.W, 1) > 0).sum())
check("ограничений конфликтности не менее 10", pairs >= 10, f"конфликтных пар={pairs}")

print("== 2. Фитнес: независимая перепроверка формул ==")
rng = np.random.default_rng(77)
for name, s in [("все экзамены в слоте 0", np.zeros(E, dtype=np.int64)),
                ("случайное расписание", rng.integers(0, S, E))]:
    f, h, sf = prob.evaluate(s)
    check(f"hard совпадает с подсчётом по студентам ({name})", h == hard_by_students(s), f"hard={h}")
    check(f"soft совпадает с подсчётом по студентам ({name})", sf == soft_by_students(s), f"soft={sf}")
    check(f"fitness = 100000*hard + soft ({name})", f == inst["hard_w"] * h + sf)

print("== 3. Ремонт восстанавливает допустимость ==")
all_ok = True
for _ in range(20):
    s2, steps, ok = prob.repair(rng.integers(0, S, E), rng)
    all_ok &= (hard_by_students(s2) == 0)
check("20 случайных расписаний после ремонта допустимы", all_ok)

print("== 4. Воспроизводимость и бюджет ==")
r1 = examga.ga_run(prob, seed=1001, mode="repair", mutation="random")
r2 = examga.ga_run(prob, seed=1001, mode="repair", mutation="random")
check("одинаковый seed даёт идентичный результат",
      r1["schedule"] == r2["schedule"] and r1["soft"] == r2["soft"], f"soft={r1['soft']}")
check("бюджет оценок соблюдён", r1["evals"] in (12000, 12001),
      f"evals={r1['evals']} (12000 + 1 контрольная переоценка лучшего)")
check("лучшее решение запуска допустимо (независимо)", hard_by_students(np.array(r1["schedule"])) == 0)

print("== 5. Артефакты серии (results/) ==")
if not os.path.exists("results/runs.csv"):
    warn("results/runs.csv нет — сначала запусти: python run_experiments.py --runs 20")
else:
    rows = list(csv.DictReader(open("results/runs.csv", encoding="utf-8")))
    ga = [r for r in rows if r["config"] != "rand_feas"]
    check("все лучшие решения ГА допустимы (hard=0)", all(int(r["hard"]) == 0 for r in ga))
    cnt = Counter(r["config"] for r in rows)
    for c, n in cnt.items():
        if n < 20:
            warn(f"конфигурация {c}: {n} запусков (для отчёта нужно 20)")
    if os.path.exists("results/summary.csv"):
        sm = {r["config"]: float(r["mean"]) for r in csv.DictReader(open("results/summary.csv", encoding="utf-8"))}
        good = True
        for c in cnt:
            v = np.mean([int(r["soft"]) for r in rows if r["config"] == c])
            good &= abs(v - sm[c]) <= 0.15
        check("summary.csv согласован с runs.csv", good)
    if os.path.exists("results/best_run.json"):
        br = json.load(open("results/best_run.json"))
        s = np.array(br["schedule"])
        check("best_run: допустимость независимым подсчётом", hard_by_students(s) == 0)
        f, h, sf = prob.evaluate(s)
        check("best_run: soft совпадает с пересчётом", sf == br["soft"], f"soft={sf}")
        check("best_run = минимум среди запусков ГА", br["soft"] == min(int(r["soft"]) for r in ga))
    else:
        warn("best_run.json нет")

print()
if all(ok_flags):
    print(f"ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ: {sum(ok_flags)}/{len(ok_flags)} (предупреждений: {len(warns)})")
    sys.exit(0)
else:
    print(f"ЕСТЬ ОШИБКИ: провалено {ok_flags.count(False)} проверок")
    sys.exit(1)