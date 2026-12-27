"""Does your model need retraining every night? Replays a log of updates in time order and scores one question after each update,
"will this be done within N hours?", asked of a program that learns from each answer and of gradient boosting refitted on a schedule.

    python compare.py incident_event_log.csv
    python compare.py export.csv --id key --time updated --state status --done Done Closed --facts assignee,project,type --format %Y-%m-%dT%H:%M:%S
"""
import argparse, csv, json
from collections import deque
from datetime import datetime, timezone
from math import log2
from learner import Learner, Rates

DAY = 86400
UCI = dict(id='number', time='sys_updated_at', state='incident_state', done=['Resolved', 'Closed'], format='%d/%m/%Y %H:%M',
           facts='assignment_group,assigned_to,category,subcategory,u_symptom,location,opened_by,caller_id,sys_updated_by,priority,contact_type')

def read(path, a):
    """Updates in time order; updates of one time keep the order of the file."""
    with open(path, newline='', encoding='utf-8-sig') as f:
        first = f.readline(); f.seek(0); mark = max(',;\t', key=first.count)
        rows = [(int(datetime.strptime(r[a.time], a.format).replace(tzinfo=timezone.utc).timestamp()), r) for r in csv.DictReader(f, delimiter=mark)]
    return sorted(rows, key=lambda r: r[0])

def cases(rows, a):
    """One case for each update of a thing that is not done: what was known then, and whether it was done within the hours. Asked only while the whole wait still lies in the log."""
    facts, done, end, ends, answers = a.facts.split(','), set(a.done), rows[-1][0], {}, [None] * len(rows)
    for i in range(len(rows) - 1, -1, -1):
        t, r = rows[i]
        if r[a.state] in done: ends[r[a.id]] = t
        elif t + a.hours * 3600 <= end and (not a.until or t < a.until): answers[i] = int(ends.get(r[a.id], 1e18) - t <= a.hours * 3600)
    things, out, over = {}, [], set()
    for (t, r), y in zip(rows, answers):
        opened, last, count, before, moves, had = things.get(r[a.id], (t, t, 0, '', 0, None))
        now = [r[f] for f in facts]; moves += sum(x != z for x, z in zip(now, had or now)); hour = t // 3600 % 24; week = (t // DAY + 3) % 7
        if a.once and r[a.state] in done: over.add(r[a.id])
        if y is not None and r[a.id] not in over: out.append((t, r[a.id], y, [r[a.state], before] + now, [log2(1 + (t - opened) / 3600), log2(1 + (t - last) / 3600), count, moves, hour, week]))
        things[r[a.id]] = (opened, t, count + 1, r[a.state], moves, now)
    return out

def online(cs, a, rate, half):
    """Every case answered in turn; its answer is learned once the hours have passed, never before. Returns the chances, and for each case the numbers it saw, so a rival gets the same."""
    m, rates, wait, ps, seen = Learner(rate), Rates(half), deque(), [], []
    for t, _, y, words, nums in cs:
        while wait and wait[0][0] <= t:
            _, x, names, ans = wait.popleft(); m.learn(x, ans)
            for n in names: rates.learn(n, t / DAY, ans)
        names = [f'{j}={w}' for j, w in enumerate(words)]; r = [rates.get(n, t / DAY) for n in names]; state = words[0]
        x = ['', *names, *(f'{state}|{n}' for n in names[1:])]
        for j, v in enumerate(nums): b = f'n{j}={round(2 * v) if j < 2 else min(int(v), 24)}'; x += b, f'{state}|{b}'
        for j, (p, n) in enumerate(r): b = f'r{j}={round(10 * p)}'; x += b, f'{b}|{min(int(log2(1 + n)), 5)}'
        x.append(f'n0={round(nums[0])}|n1={round(nums[1])}|{state}')
        ps.append(m.predict(x)); seen.append(nums + [p for p, _ in r] + [log2(1 + n) for _, n in r]); wait.append((t + a.hours * 3600, x, names, y))
    return ps, seen, m

def table(cs, seen, before):
    """The rival's columns: the same numbers, and each word as one of its 200 commonest before the scored part, or 'other'."""
    import numpy as np
    W = np.array([c[3] for c in cs], object); old = np.array([c[0] < before for c in cs]); cols = []
    for j in range(W.shape[1]):
        names, n = np.unique(W[old, j].astype(str), return_counts=True); top = {v: k + 1 for k, v in enumerate(names[np.argsort(-n, kind='stable')][:200])}
        cols.append([top.get(v, 0) for v in W[:, j]])
    X = np.hstack([np.array(seen, float), np.array(cols, float).T]); return X, [False] * len(seen[0]) + [True] * len(cols)

def boosting(X, cat, t, y, a, start, every, make, window=0):
    """Refitted at `start`, then each `every` days (0: never again), on every answer known by then, or only those asked in the last `window` days."""
    import numpy as np
    out = np.full(len(y), np.nan); days = [start + k * every * DAY for k in range((t[-1] - start) // (every * DAY) + 1)] if every else [start]
    from joblib import Parallel, delayed
    def one(d, e):
        m, w = (t + a.hours * 3600 <= d) & (t >= d - (window or 1e6) * DAY), (t >= d) & (t < e); return w, make(cat).fit(X[m], y[m]).predict_proba(X[w])[:, 1] if w.any() else []
    for w, p in Parallel(a.jobs)(delayed(one)(d, e) for d, e in zip(days, [*days[1:], t[-1] + 1])): out[w] = p
    return out

def model(rate=.05, leaves=31, least=50, rounds=100):
    from sklearn.ensemble import HistGradientBoostingClassifier as B
    return lambda cat: B(learning_rate=rate, max_leaf_nodes=leaves, min_samples_leaf=least, max_iter=rounds, l2_regularization=5., categorical_features=cat, max_features=.5, early_stopping=False, random_state=0)

def loss(p, y):
    import numpy as np
    p = np.clip(p, 1e-4, 1 - 1e-4); return -(y * np.log(p) + (1 - y) * np.log(1 - p))

def auc(p, y):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p))

def against(p, q, y, t, days=3):
    """How much worse p is than q in log loss, with a 95% interval from 2,000 draws of blocks of days."""
    import numpy as np
    g = np.random.default_rng(0); b = t // (days * DAY); u = np.unique(b); s = lambda v: np.array([v[b == k].sum() for k in u]); a, c = s(loss(p, y)), s(loss(q, y))
    i = g.integers(0, len(u), (2000, len(u))); r = a[i].sum(1) / c[i].sum(1) - 1; return [float(a.sum() / c.sum() - 1), *map(float, np.quantile(r, [.025, .975]))]

def args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument('log')
    for k, v in UCI.items(): p.add_argument('--' + k, default=v, **({'nargs': '+'} if k == 'done' else {}))
    p.add_argument('--hours', type=float, default=24); p.add_argument('--first', type=float, default=.4, help='share of the cases before the first score'); p.add_argument('--once', action='store_true', help='a thing is over at its first done update: for a log whose state column names what happened'); p.add_argument('--until', help='ask nothing from this day on, YYYY-MM-DD')
    p.add_argument('--every', default='1,7,30,0', help='days between refits, the first is what the rest is held against; 0 is never'); p.add_argument('--window', type=int, default=0, help='the rival learns from the last so many days only; 0 is all'); p.add_argument('--jobs', type=int, default=4); p.add_argument('--json', help='also write the result here')
    a = p.parse_args(argv); a.until = a.until and int(datetime.strptime(a.until, '%Y-%m-%d').replace(tzinfo=timezone.utc).timestamp()); return a

def main(a):
    import time, numpy as np
    cs = cases(read(a.log, a), a)
    if len(cs) < 2000 or len({c[2] for c in cs}) < 2: raise SystemExit(f'{len(cs)} questions with an answer: too few, or all answered alike. Check --state, --done and --hours.')
    t = np.array([c[0] for c in cs]); y = np.array([c[2] for c in cs]); start = int(np.quantile(t, a.first)) // DAY * DAY + DAY; L = t >= start
    at = time.process_time(); ps, seen, m = online(cs, a, RATE, HALF); took = time.process_time() - at; X, cat = table(cs, seen, start)
    name = lambda e: f'refitted every {e} days' if e > 1 else 'refitted each night' if e else 'fitted once'; every = list(map(int, a.every.split(',')))
    arms = {name(e): boosting(X, cat, t, y, a, start, e, model(), a.window) for e in every}; base = name(every[0])
    arms = {**arms, 'learns from each answer': np.array(ps), 'one rate for all': np.full(len(y), y[~L].mean())}
    out = dict(questions=int(L.sum()), things=len({c[1] for c, l in zip(cs, L) if l}), days=int((t[-1] - start) // DAY + 1), yes=float(y[L].mean()), asked=len(cs), facts=len(m.n), seconds=took, arms={})
    print(f"{out['questions']:,} questions on {out['things']:,} things over {out['days']} days; {out['yes']:.0%} yes.\nThe learner answered and learned {len(cs):,} in {took:.0f} s of one core and holds {len(m.n):,} facts.\n")
    print(f"{'':25}{'log loss':>9}{'AUC':>7}   log loss against '{base}' (95% interval); above 0 is worse")
    for k, p in arms.items():
        d = against(p[L], arms[base][L], y[L], t[L]); out['arms'][k] = dict(loss=float(loss(p[L], y[L]).mean()), auc=auc(p[L], y[L]), against=d, weeks=against(p[L], arms[base][L], y[L], t[L], 7))
        print(f"{k:25}{out['arms'][k]['loss']:9.4f}{out['arms'][k]['auc']:7.3f}" + ('' if k == base else f'   {d[0]:+.1%} ({d[1]:+.1%} to {d[2]:+.1%})'))
    if a.json:
        with open(a.json, 'w') as f: json.dump(out, f, indent=1)

RATE, HALF = .03, 14.  # chosen on the first 40% of the ticket log
if __name__ == '__main__': main(args())
