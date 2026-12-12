"""Welch tests with Holm correction from the reported means and SDs (10 runs),
and a session-level cluster bootstrap for use with real per-image scores."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

COMPARISONS = [("full", "parallel", "map50"), ("full", "parallel", "iou"),
               ("full", "forward_only", "map50"), ("full", "reverse_only", "iou"),
               ("full", "concat", "map50"), ("full", "concat", "iou"),
               ("parallel", "forward_only", "map50"), ("parallel", "reverse_only", "iou")]


def welch(m1, s1, m2, s2, n=10):
    res = stats.ttest_ind_from_stats(m1, s1, n, m2, s2, n, equal_var=False)
    v1, v2 = s1 ** 2 / n, s2 ** 2 / n
    df = (v1 + v2) ** 2 / (v1 ** 2 / (n - 1) + v2 ** 2 / (n - 1))
    half = stats.t.ppf(0.975, df) * np.sqrt(v1 + v2)
    d = (m1 - m2) / np.sqrt((s1 ** 2 + s2 ** 2) / 2)
    return {"diff": m1 - m2, "ci_low": m1 - m2 - half, "ci_high": m1 - m2 + half,
            "t": res.statistic, "df": df, "d": d, "p": res.pvalue}


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adj = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty_like(p)
    out[order] = np.minimum(adj, 1)
    return out


def cluster_bootstrap(diff, session_ids, n_boot=10000, seed=0):
    """95% CI of a mean paired per-image difference, resampling whole sessions.
    Not for mAP, which must be recomputed on each resample."""
    g = pd.DataFrame({"d": diff, "s": session_ids}).groupby("s")["d"]
    sums, counts = g.sum().to_numpy(), g.count().to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(sums), (n_boot, len(sums)))
    return np.percentile(sums[idx].sum(1) / counts[idx].sum(1), [2.5, 97.5])


def table():
    path = Path(__file__).resolve().parents[1] / "results" / "interaction_ablation.csv"
    r = pd.read_csv(path).set_index("variant")
    rows = []
    for a, b, m in COMPARISONS:
        rows.append({"comparison": f"{a} vs {b}", "metric": m,
                     **welch(r.loc[a, m + "_mean"], r.loc[a, m + "_sd"],
                             r.loc[b, m + "_mean"], r.loc[b, m + "_sd"])})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p"])
    return out


if __name__ == "__main__":
    print(table().round(3).to_string(index=False))
