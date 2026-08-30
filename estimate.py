"""Three estimators of a rate you cannot afford to measure directly.

You have N conversations scored by a cheap biased judge, and budget to have humans read n
of them, with n much smaller than N. You want the true resolution rate.

  judge_only    mean of the judge over all N. Tight interval, wrong centre. This is what
                the dashboard shows
  human_only    mean of the human labels over the n reviewed. Right centre, interval too
                wide to bill on
  corrected     the judge's mean over everything, plus the mean judge-to-human
                DIFFERENCE measured on the sample

The third is a difference estimator, the same idea as prediction-powered inference and
about eighty years older than that name. It is unbiased for whatever the human labels
measure, and its variance is driven by the variance of the DISAGREEMENT rather than the
variance of the outcome. Since a decent judge agrees with the human most of the time, the
disagreement has far less variance than the outcome does, and the interval collapses:

    theta_hat = mean_N(judge) + mean_n(human - judge)
    Var       = Var_N(judge)/N + Var_n(human - judge)/n

Stratifying the correction by intent buys more, because the judge's bias here is not a
constant. It is a different constant per segment, which is exactly the case where a
single global correction leaves per-segment numbers wrong while the aggregate looks fine.
"""
import math, random, statistics as st
from collections import defaultdict

Z95 = 1.959964


def _var(xs):
    return st.pvariance(xs) if len(xs) > 1 else 0.0


def judge_only(rows):
    j = [r["judge_resolved"] for r in rows]
    p = st.mean(j)
    return p, Z95 * math.sqrt(p * (1 - p) / len(j))


def human_only(sample, labels):
    p = st.mean(labels)
    return p, Z95 * math.sqrt(p * (1 - p) / len(labels))


def corrected(rows, sample, labels):
    """Global difference correction."""
    N = len(rows)
    pj = st.mean(r["judge_resolved"] for r in rows)
    d = [h - s["judge_resolved"] for s, h in zip(sample, labels)]
    theta = pj + st.mean(d)
    var = pj * (1 - pj) / N + _var(d) / len(d)
    return theta, Z95 * math.sqrt(var)


def corrected_stratified(rows, sample, labels, key="intent"):
    """Difference correction applied within each stratum, reweighted by stratum volume.

    Also the only one of the four that produces a per-stratum number you can defend,
    which for outcome-based billing is the number that actually goes on an invoice."""
    N = len(rows)
    by_k = defaultdict(list)
    for r in rows:
        by_k[r[key]].append(r["judge_resolved"])
    samp = defaultdict(list)
    for s, h in zip(sample, labels):
        samp[s[key]].append(h - s["judge_resolved"])

    theta, var, per = 0.0, 0.0, {}
    for k, js in by_k.items():
        w = len(js) / N
        pj = st.mean(js)
        d = samp.get(k, [])
        if len(d) >= 2:
            adj, v = st.mean(d), _var(d) / len(d)
        elif len(d) == 1:
            adj, v = d[0], 0.25            # one observation: assume the worst
        else:
            adj, v = 0.0, 0.25             # unsampled stratum: no correction, wide
        t_k = min(max(pj + adj, 0.0), 1.0)
        per[k] = {"weight": w, "judge": pj, "corrected": t_k, "n_labeled": len(d)}
        theta += w * t_k
        var += w * w * (pj * (1 - pj) / len(js) + v)
    return theta, Z95 * math.sqrt(var), per


# ------------------------------------------------------------------ evaluation
def monte_carlo(rows, n_label=250, reps=400, seed=11):
    """Draw a fresh human-review sample `reps` times and score every estimator on
    bias, RMSE, interval width, and whether the 95% interval actually covers truth.

    Coverage is the one that decides whether any of this is usable. An interval that
    is tight and covers 60% of the time is worse than no interval at all, because it
    is a precise claim that is wrong more often than it says."""
    import conversations
    truth = st.mean(r["_true_resolved"] for r in rows)
    out = defaultdict(lambda: {"est": [], "half": [], "cover": 0})
    rnd = random.Random(seed)

    for _ in range(reps):
        sample = rnd.sample(rows, n_label)
        labels = [conversations.human_label(r, rnd) for r in sample]
        for name, (e, h) in (
                ("judge only", judge_only(rows)),
                ("human sample only", human_only(sample, labels)),
                ("corrected", corrected(rows, sample, labels)),
                ("corrected, stratified", corrected_stratified(rows, sample, labels)[:2])):
            o = out[name]
            o["est"].append(e)
            o["half"].append(h)
            o["cover"] += abs(e - truth) <= h

    res = []
    for name, o in out.items():
        est = o["est"]
        res.append({"estimator": name, "mean": st.mean(est),
                    "bias": st.mean(est) - truth,
                    "rmse": math.sqrt(st.mean((e - truth) ** 2 for e in est)),
                    "half_width": st.mean(o["half"]),
                    "coverage": o["cover"] / reps})
    return truth, res


def label_budget_curve(rows, sizes=(50, 100, 250, 500, 1000, 2000), reps=200, seed=23):
    import conversations
    truth = st.mean(r["_true_resolved"] for r in rows)
    rnd = random.Random(seed)
    out = []
    for n in sizes:
        h_half, c_half, h_rmse, c_rmse = [], [], [], []
        for _ in range(reps):
            sample = rnd.sample(rows, n)
            labels = [conversations.human_label(r, rnd) for r in sample]
            e1, w1 = human_only(sample, labels)
            e2, w2 = corrected_stratified(rows, sample, labels)[:2]
            h_half.append(w1); c_half.append(w2)
            h_rmse.append((e1 - truth) ** 2); c_rmse.append((e2 - truth) ** 2)
        out.append({"n": n, "human_half": st.mean(h_half), "corrected_half": st.mean(c_half),
                    "human_rmse": math.sqrt(st.mean(h_rmse)),
                    "corrected_rmse": math.sqrt(st.mean(c_rmse))})
    return out


def segment_bias(rows):
    by = defaultdict(lambda: {"n": 0, "judge": 0, "true": 0})
    for r in rows:
        b = by[r["intent"]]
        b["n"] += 1
        b["judge"] += r["judge_resolved"]
        b["true"] += r["_true_resolved"]
    out = []
    for k, b in by.items():
        j, t = b["judge"] / b["n"], b["true"] / b["n"]
        out.append({"intent": k, "n": b["n"], "judge": j, "true": t, "bias": j - t})
    return sorted(out, key=lambda r: -r["bias"])


def judge_quality_sweep(fp_polite_values=(0.62, 0.45, 0.30, 0.18, 0.08),
                        n_label=250, reps=150, seed=31):
    """How much is the correction worth, as a function of how good the judge is.

    The difference estimator's variance is driven by the variance of the DISAGREEMENT
    between judge and human. So the precision it buys is not a property of the method,
    it is a property of the judge. A judge that disagrees with a human 20% of the time
    leaves almost as much variance as having no judge at all. A judge that disagrees 5%
    of the time collapses the interval.

    Reporting this curve rather than a single number is the difference between a result
    and a sales figure, and it is also the practical answer to "should we spend the next
    week on a better judge or on more human labels".
    """
    import conversations
    out = []
    for fp in fp_polite_values:
        orig = conversations.JUDGE_FP_POLITE
        conversations.JUDGE_FP_POLITE = fp
        rows = conversations.build()
        conversations.JUDGE_FP_POLITE = orig

        rnd = random.Random(seed)
        disagree, h_half, c_half = [], [], []
        for _ in range(reps):
            sample = rnd.sample(rows, n_label)
            labels = [conversations.human_label(r, rnd) for r in sample]
            disagree.append(st.mean(abs(h - s["judge_resolved"])
                                    for s, h in zip(sample, labels)))
            h_half.append(human_only(sample, labels)[1])
            c_half.append(corrected_stratified(rows, sample, labels)[1])
        out.append({"fp_polite": fp,
                    "judge_rate": st.mean(r["judge_resolved"] for r in rows),
                    "disagreement": st.mean(disagree),
                    "human_half": st.mean(h_half),
                    "corrected_half": st.mean(c_half),
                    "ratio": st.mean(c_half) / st.mean(h_half)})
    return out
