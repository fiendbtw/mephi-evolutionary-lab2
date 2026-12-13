"""examga.py — ЛР №2, вариант 19: ГА для расписания экзаменов.
Представление: вектор временных слотов s[exam] in {0..S-1}.
Фитнес (минимизация): HARD_W*конфликты + proximity(Картер) + LAM_CAP*переполнение.
"""
import json
import time
import numpy as np

# ------------------------- Генерация инстанса -------------------------
def generate_instance(seed=20261214, E=24, S=14, n_prog=6, stud_per_prog=30,
                      exams_per_prog=7, exams_per_stud=5, cap=85, lam_cap=8, hard_w=100000):
    """Синтетические данные: 6 учебных планов, 180 студентов, 24 экзамена, S слотов."""
    rng = np.random.default_rng(seed)
    n_stud = n_prog * stud_per_prog
    order = rng.permutation(E)                      # гарантируем покрытие всех экзаменов
    programs = [set() for _ in range(n_prog)]
    for k, ex in enumerate(order):
        programs[k % n_prog].add(int(ex))
    for p in range(n_prog):
        while len(programs[p]) < exams_per_prog:
            programs[p].add(int(rng.integers(E)))
    programs = [sorted(p) for p in programs]
    enroll = np.zeros((n_stud, E), dtype=np.int64)  # матрица студент x экзамен
    for p in range(n_prog):
        for k in range(stud_per_prog):
            sid = p * stud_per_prog + k
            enroll[sid, rng.choice(programs[p], exams_per_stud, replace=False)] = 1
    W = (enroll.T @ enroll).astype(np.int64)        # W[i,j] = общие студенты
    np.fill_diagonal(W, 0)
    prox = np.zeros(2 * S + 1, dtype=np.int64)
    prox[1:6] = [16, 8, 4, 2, 1]                    # веса близости (Carter et al., 1996)
    return dict(seed=seed, E=E, S=S, n_students=n_stud, cap=cap, lam_cap=lam_cap,
                hard_w=hard_w, prox=prox.tolist(), programs=programs,
                enroll=enroll.tolist(), W=W.tolist(), enroll_cnt=enroll.sum(axis=0).tolist())

# ------------------------- Задача и фитнес -------------------------
class Problem:
    def __init__(self, inst):
        self.E, self.S = inst["E"], inst["S"]
        self.cap, self.lam_cap, self.hard_w = inst["cap"], inst["lam_cap"], inst["hard_w"]
        self.n_students = inst["n_students"]
        self.W = np.array(inst["W"], dtype=np.int64)
        self.enroll_cnt = np.array(inst["enroll_cnt"], dtype=np.int64)
        self.prox = np.array(inst["prox"], dtype=np.int64)
        self.slots = np.arange(self.S)
        self.evals = 0           # полные оценки фитнеса (бюджет)
        self.local_checks = 0    # локальные проверки в ремонте/направленной мутации

    def evaluate(self, s):
        self.evals += 1
        d = np.abs(s[:, None] - s[None, :])
        hard = int((self.W * (d == 0)).sum()) // 2          # студенческие конфликты
        prox = int((self.W * self.prox[d]).sum()) // 2      # штраф близости
        loads = np.bincount(s, weights=self.enroll_cnt, minlength=self.S)
        over = int(np.maximum(0, loads - self.cap).sum())   # переполнение слотов
        return self.hard_w * hard + prox + self.lam_cap * over, hard, prox + self.lam_cap * over

    def slot_scores(self, i, s):
        """(hard, soft) для переноса экзамена i в каждый слот — векторизованно."""
        self.local_checks += 1
        row = self.W[i]
        hard_all = (s[None, :] == self.slots[:, None]) @ row
        prox_all = self.prox[np.abs(self.slots[:, None] - s[None, :])] @ row
        loads = np.bincount(s, weights=self.enroll_cnt, minlength=self.S)
        a, ei = s[i], self.enroll_cnt[i]
        over_t = np.maximum(0, loads + ei - self.cap) - np.maximum(0, loads - self.cap)
        over_a = max(0, loads[a] - ei - self.cap) - max(0, loads[a] - self.cap)
        soft_all = prox_all + self.lam_cap * (over_t + over_a)
        soft_all[a] = prox_all[a]
        return hard_all, soft_all

    def conflicts_per_exam(self, s):
        return (self.W * (s[:, None] == s[None, :])).sum(axis=1)

    def repair(self, s, rng, max_steps=None):
        """Жадный ремонт жёстких нарушений: чиним самый конфликтный экзамен."""
        max_steps = max_steps or 8 * self.E
        s = s.copy(); steps = 0; best_hard = None; stall = 0
        while steps < max_steps:
            conf = self.conflicts_per_exam(s)
            total = int(conf.sum()) // 2
            if total == 0:
                return s, steps, True
            if best_hard is None or total < best_hard:
                best_hard, stall = total, 0
            else:
                stall += 1
            if stall > 2 * self.E:   # стагнация — случайный «пинок» конфликтным генам
                bad = np.where(conf > 0)[0]
                s[bad] = rng.integers(0, self.S, len(bad)); stall = 0; steps += 1
                continue
            i = int(rng.choice(np.where(conf == conf.max())[0]))
            hard_all, soft_all = self.slot_scores(i, s)
            key = hard_all.astype(np.float64) * 1e9 + soft_all
            t = int(rng.choice(np.where(key == key.min())[0]))
            if t == s[i]:
                cand = np.where(hard_all == hard_all.min())[0]
                cand = cand[cand != s[i]]
                if len(cand):
                    t = int(rng.choice(cand))
            s[i] = t; steps += 1
        return s, steps, bool(self.conflicts_per_exam(s).sum() == 0)

# ------------------------- Операторы -------------------------
def cx_uniform(p1, p2, rng):
    child = p1.copy(); m = rng.random(len(p1)) < 0.5
    child[m] = p2[m]
    return child

def cx_slotblock(p1, p2, rng, S):
    """Слотовый кроссовер (аналог GPX): целые классы-слоты от p1, остальные гены от p2."""
    chosen = rng.choice(S, size=S // 2, replace=False)
    child = p2.copy(); m = np.isin(p1, chosen)
    child[m] = p1[m]
    return child

def mut_random(s, rng, pm, prob):
    m = rng.random(len(s)) < pm
    s[m] = rng.integers(0, prob.S, m.sum())
    return s

def mut_guided(s, rng, pm, prob):
    """Направленная мутация: стохастический шаг улучшения (сначала hard, потом soft)."""
    if rng.random() < pm * len(s):
        conf = prob.conflicts_per_exam(s)
        if conf.sum() > 0:
            i = int(rng.choice(len(s), p=conf / conf.sum()))
        else:
            d = np.abs(s[:, None] - s[None, :])
            soft_i = (prob.W * prob.prox[d]).sum(axis=1) + 1
            i = int(rng.choice(len(s), p=soft_i / soft_i.sum()))
        hard_all, soft_all = prob.slot_scores(i, s)
        key = hard_all.astype(np.float64) * 1e9 + soft_all
        s[i] = int(rng.choice(np.where(key == key.min())[0]))
    return s

# ------------------------- Генетический алгоритм -------------------------
def ga_run(prob, seed, mode="penalty", mutation="random", crossover="slotblock",
           pop_size=60, budget=12000, pc=0.8, pm=None, tour_k=3, n_elite=2):
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    E, S = prob.E, prob.S
    pm = pm if pm is not None else 1.0 / E
    mut = mut_random if mutation == "random" else mut_guided
    do_repair = (mode == "repair")
    prob.evals = 0; prob.local_checks = 0
    repair_steps = 0; repair_fail = 0; n_feasible = 0
    best_soft_feas = None
    history = []

    def eval_one(s):
        nonlocal repair_steps, repair_fail, n_feasible, best_soft_feas
        if do_repair:
            s, st, ok = prob.repair(s, rng)
            repair_steps += st; repair_fail += (not ok)
        f, h, sf = prob.evaluate(s)
        if h == 0:
            n_feasible += 1
            if best_soft_feas is None or sf < best_soft_feas:
                best_soft_feas = sf
        return s, f, h, sf

    pop, fits = [], []
    for _ in range(pop_size):
        s, f, h, sf = eval_one(rng.integers(0, S, E))
        pop.append(s); fits.append((f, h, sf))
    fits_arr = np.array([x[0] for x in fits])
    best_s = pop[int(fits_arr.argmin())].copy(); best_f = fits_arr.min()
    history.append(best_soft_feas)
    while prob.evals < budget:
        order = np.argsort(fits_arr)
        new_pop = [pop[i].copy() for i in order[:n_elite]]
        new_fits = [fits[i] for i in order[:n_elite]]
        while len(new_pop) < pop_size and prob.evals < budget:
            def tour():
                idx = rng.integers(0, pop_size, tour_k)
                return pop[idx[np.argmin(fits_arr[idx])]]
            p1, p2 = tour(), tour()
            child = p1.copy()
            if rng.random() < pc:
                child = cx_uniform(p1, p2, rng) if crossover == "uniform" else cx_slotblock(p1, p2, rng, S)
            child = mut(child, rng, pm, prob)
            s, f, h, sf = eval_one(child)
            new_pop.append(s); new_fits.append((f, h, sf))
        pop = new_pop; fits = new_fits
        fits_arr = np.array([x[0] for x in new_fits])
        ib = int(fits_arr.argmin())
        if fits_arr[ib] < best_f:
            best_f = fits_arr[ib]; best_s = pop[ib].copy()
        history.append(best_soft_feas)
    f, h, sf = prob.evaluate(best_s)
    return dict(best_f=int(best_f), hard=int(h), soft=int(sf), schedule=best_s.tolist(),
                evals=prob.evals, local_checks=prob.local_checks, gens=len(history) - 1,
                repair_steps=repair_steps, repair_fail=repair_fail,
                feasible_frac=n_feasible / prob.evals, time_s=time.perf_counter() - t0,
                history=history)

# ------------------------- Базовые методы -------------------------
def dsatur(prob, rng=None):
    """Конструктивная эвристика DSATUR (Brélaz, 1979): насыщенность -> степень -> min(hard, soft)."""
    E, S, W, ec = prob.E, prob.S, prob.W, prob.enroll_cnt
    s = np.full(E, -1, dtype=np.int64)
    sat = [set() for _ in range(E)]; deg = (W > 0).sum(axis=1)
    for _ in range(E):
        un = np.where(s < 0)[0]
        i = max(un, key=lambda j: (len(sat[j]), deg[j], -j if rng is None else rng.random()))
        asg = s >= 0; wa = W[i][asg]; sa = s[asg]
        loads = np.bincount(s[asg], weights=ec[asg], minlength=S)
        keys = []
        for t in range(S):
            h = int(wa @ (sa == t)); p = int(wa @ prob.prox[np.abs(t - sa)])
            o = max(0, loads[t] + ec[i] - prob.cap) - max(0, loads[t] - prob.cap)
            keys.append((h, p + prob.lam_cap * o, t if rng is None else rng.random(), t))
        t = min(keys)[3]; s[i] = t
        for j in range(E):
            if W[i, j] > 0 and s[j] < 0:
                sat[j].add(t)
    return s

def random_feasible_search(prob, seed, budget=12000):
    """Случайный допустимый поиск при том же бюджете полных оценок."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    prob.evals = 0; prob.local_checks = 0
    best_f = None; best_s = None; best_soft = None; n_ok = 0; steps = 0
    while prob.evals < budget:
        s, st, ok = prob.repair(rng.integers(0, prob.S, prob.E), rng)
        steps += st
        f, h, sf = prob.evaluate(s)
        n_ok += ok
        if ok and (best_f is None or f < best_f):
            best_f, best_s, best_soft = f, s.copy(), sf
    return dict(best_f=int(best_f), soft=int(best_soft), schedule=best_s.tolist(),
                evals=prob.evals, local_checks=prob.local_checks,
                feasible_frac=n_ok / prob.evals, repair_steps=steps,
                time_s=time.perf_counter() - t0)