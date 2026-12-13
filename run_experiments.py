"""run_experiments.py — серии запусков, CSV, графики, лучшее расписание (ЛР №2, вариант 19).
Запуск:  python run_experiments.py --runs 20 --budget 12000 --seed0 1000
Все текстовые файлы пишутся в UTF-8.
"""
import argparse, csv, json, os, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import examga

CONFIGS = {  # имя -> (mode, mutation, crossover)
    "pen_random":  ("penalty", "random", "slotblock"),
    "pen_guided":  ("penalty", "guided", "slotblock"),
    "rep_random":  ("repair",  "random", "slotblock"),
    "rep_guided":  ("repair",  "guided", "slotblock"),
    "uni_random":  ("repair",  "random", "uniform"),
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--budget", type=int, default=12000)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--data-seed", type=int, default=20261214)
    ap.add_argument("--configs", default="all")
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    inst = examga.generate_instance(seed=args.data_seed)
    with open(os.path.join(args.outdir, "instance.json"), "w", encoding="utf-8") as f:
        json.dump(inst, f, ensure_ascii=False, indent=1)
    prob = examga.Problem(inst)
    cfgs = list(CONFIGS) if args.configs == "all" else args.configs.split(",")

    # файл конфигурации эксперимента (требование ТЗ 1.3)
    config = dict(runs=args.runs, budget=args.budget, seed0=args.seed0, data_seed=args.data_seed,
                  configs=cfgs,
                  ga=dict(pop_size=60, pc=0.8, pm="1/E", tour_k=3, n_elite=2,
                          stop="бюджет полных оценок фитнеса"),
                  data=dict(E=inst["E"], S=inst["S"], n_students=inst["n_students"],
                            cap=inst["cap"], lam_cap=inst["lam_cap"], hard_w=inst["hard_w"],
                            prox_weights=[16, 8, 4, 2, 1]),
                  baselines=["dsatur", "random_feasible_search"])
    with open(os.path.join(args.outdir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=1)

    all_runs, histories = [], {}
    best_overall = None
    for cfg in cfgs:
        mode, mut, cx = CONFIGS[cfg]
        hs = []
        for k in range(args.runs):
            r = examga.ga_run(prob, seed=args.seed0 + k, mode=mode, mutation=mut,
                              crossover=cx, budget=args.budget)
            all_runs.append(dict(config=cfg, run=k, seed=args.seed0 + k, soft=r["soft"],
                                 hard=r["hard"], feasible_frac=round(r["feasible_frac"], 4),
                                 evals=r["evals"], local_checks=r["local_checks"],
                                 repair_steps=r["repair_steps"], repair_fail=r["repair_fail"],
                                 time_s=round(r["time_s"], 3),
                                 cost_per_student=round(r["soft"]/inst["n_students"], 4)))
            hs.append(r["history"])
            if r["hard"] == 0 and (best_overall is None or r["soft"] < best_overall["soft"]):
                best_overall = dict(r, config=cfg, seed=args.seed0 + k)
        histories[cfg] = hs
        print(f"{cfg}: mean={np.mean([x['soft'] for x in all_runs if x['config']==cfg]):.1f}")
    with open(os.path.join(args.outdir, "best_run.json"), "w", encoding="utf-8") as f:
        json.dump(best_overall, f, ensure_ascii=False)

    # случайный допустимый поиск (baseline, тот же бюджет)
    for k in range(args.runs):
        r = examga.random_feasible_search(prob, seed=args.seed0 + k, budget=args.budget)
        all_runs.append(dict(config="rand_feas", run=k, seed=args.seed0 + k, soft=r["soft"], hard=0,
                             feasible_frac=round(r["feasible_frac"],4), evals=r["evals"],
                             local_checks=r["local_checks"], repair_steps=r["repair_steps"], repair_fail=0,
                             time_s=round(r["time_s"],3),
                             cost_per_student=round(r["soft"]/inst["n_students"],4)))
    # DSATUR
    s_det = examga.dsatur(prob); _, hd, sd = prob.evaluate(s_det)
    ds_rand = []
    for k in range(args.runs):
        s = examga.dsatur(prob, np.random.default_rng(args.seed0 + k)); _, h, sf = prob.evaluate(s)
        ds_rand.append(sf if h == 0 else None)

    # CSV
    with open(os.path.join(args.outdir, "runs.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_runs[0].keys())); w.writeheader(); w.writerows(all_runs)
    summary = []
    for cfg in cfgs + ["rand_feas"]:
        v = np.array([x["soft"] for x in all_runs if x["config"] == cfg])
        summary.append(dict(config=cfg, n=len(v), best=int(v.min()), mean=round(float(v.mean()),1),
                            median=float(np.median(v)), std=round(float(v.std(ddof=1)),1), worst=int(v.max())))
    with open(os.path.join(args.outdir, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys())); w.writeheader(); w.writerows(summary)

    # график сходимости (лучший допустимый soft по поколениям)
    fig, ax = plt.subplots(figsize=(10, 6))
    for cfg in cfgs:
        H = histories[cfg]; L = min(len(h) for h in H)
        M = np.array([[h[g] if h[g] is not None else np.nan for g in range(L)] for h in H], dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean = np.nanmean(M, axis=0); lo = np.nanmin(M, axis=0); hi = np.nanmax(M, axis=0)
        ok = np.isfinite(mean)   # поколения, где хотя бы один запуск уже нашёл допустимое решение
        g = np.arange(L)[ok]
        ax.plot(g, mean[ok], label=cfg)
        ax.fill_between(g, lo[ok], hi[ok], alpha=0.12)
    ax.set_xlabel("Поколение"); ax.set_ylabel("Лучший допустимый мягкий штраф (best-so-far)")
    ax.set_title(f"Сходимость ГА (среднее по {args.runs} запускам, полоса min–max)")
    ax.legend(); ax.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, "convergence.png"), dpi=130); plt.close()

    # boxplot
    fig, ax = plt.subplots(figsize=(11, 6))
    labels = cfgs + ["rand_feas"]; vals = [[x["soft"] for x in all_runs if x["config"] == c] for c in labels]
    try:
        bp = ax.boxplot(vals, patch_artist=True, tick_labels=labels)   # matplotlib >= 3.9
    except TypeError:
        bp = ax.boxplot(vals, patch_artist=True, labels=labels)        # более старые версии
    for p in bp["boxes"]: p.set_facecolor("#9ecae1")
    ax.axhline(sd, color="orange", ls="--", label=f"DSATUR det = {sd}")
    ax.set_ylabel("Мягкий штраф (меньше — лучше)"); ax.set_title("Распределение по запускам")
    ax.legend(); plt.xticks(rotation=20, ha="right"); plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, "boxplot.png"), dpi=130); plt.close()

    # лучшее расписание в предметной форме
    s = np.array(best_overall["schedule"]); loads = np.bincount(s, weights=prob.enroll_cnt, minlength=prob.S)
    lines = [f"# Лучшее расписание (конфигурация: {best_overall['config']}, seed={best_overall['seed']})",
             f"Мягкий штраф = {best_overall['soft']} (cost/студента = {best_overall['soft']/inst['n_students']:.2f}), конфликтов = {best_overall['hard']}",
             "", "| Экзамен | Студентов | Слот | День | Время |", "|---|---|---|---|---|"]
    for e in range(prob.E):
        t = int(s[e]); lines.append(f"| {e} | {prob.enroll_cnt[e]} | {t} | {t//2+1} | {'утро' if t%2==0 else 'день'} |")
    lines += ["", "Загрузка слотов: " + ", ".join(f"{int(x)}" for x in loads) + f" (лимит {prob.cap})"]
    with open(os.path.join(args.outdir, "best_schedule.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    ds_ok = [x for x in ds_rand if x is not None]
    print("\nDSATUR det:", sd, "| DSATUR rand mean:", np.mean(ds_ok) if ds_ok else "нет допустимых")
    print("Готово: runs.csv, summary.csv, config.json, convergence.png, boxplot.png, best_schedule.md (UTF-8)")

if __name__ == "__main__":
    main()