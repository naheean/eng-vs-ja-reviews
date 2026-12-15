"""Paired tests on the rating difference (Japanese − English) of similar pairs (notebook Section 7)."""
import numpy as np
import pandas as pd
from scipy import stats


def rating_tests(d, n_boot=5000, seed=42):
    """Wilcoxon signed-rank test, sign test and a bootstrap 95% CI of the mean difference.

    Pairs with no difference are left out of the Wilcoxon and sign tests; both need at least
    10 pairs with different ratings, otherwise their p-values are NaN.
    """
    d = np.asarray(d)
    nonzero = d[d != 0]
    out = {"pairs": len(d), "pairs with different ratings": len(nonzero),
           "mean difference": d.mean() if len(d) else np.nan}
    if len(nonzero) >= 10:
        out["Wilcoxon p-value"] = stats.wilcoxon(nonzero).pvalue
        out["sign test p-value"] = stats.binomtest(int((nonzero < 0).sum()), len(nonzero), 0.5).pvalue
    else:
        out["Wilcoxon p-value"] = out["sign test p-value"] = np.nan
    rng = np.random.default_rng(seed)
    boot = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1) if len(d) else np.array([np.nan])
    out["95% CI low"], out["95% CI high"] = np.percentile(boot, [2.5, 97.5])
    return out


def verdict(result, alpha=0.05):
    """Plain-language decision on H0, written from the numbers."""
    p = result["Wilcoxon p-value"]
    if np.isnan(p):
        return "Too few pairs with different ratings to run the test; lower the similarity threshold."
    ci = f"95% CI {result['95% CI low']:+.2f} to {result['95% CI high']:+.2f}"
    if p < alpha:
        direction = "lower" if result["mean difference"] < 0 else "higher"
        return (f"Reject H0 (Wilcoxon p = {p:.4f} < {alpha}). Japanese reviews have {direction} ratings than "
                f"similar English reviews, by {abs(result['mean difference']):.2f} stars on average ({ci}).")
    return (f"Do not reject H0 (Wilcoxon p = {p:.4f} >= {alpha}). No statistically significant rating difference "
            f"(mean difference {result['mean difference']:+.2f} stars, {ci}).")


def robustness_table(all_matches, thresholds, min_pairs=20, n_boot=2000, seed=42):
    """The same tests repeated for stricter and looser similarity thresholds (rating_test_by_threshold.csv)."""
    rows = []
    for t in sorted(set(thresholds)):
        d = all_matches.loc[all_matches["similarity_score"] >= t, "rating_diff_ja_minus_en"]
        if len(d) >= min_pairs:
            rows.append({"threshold": t, **rating_tests(d, n_boot=n_boot, seed=seed)})
    return pd.DataFrame(rows)
