import numpy as np
from scipy.stats import rankdata, wilcoxon
from itertools import product


# ==============================
# 1. Input MSE results
# Each element corresponds to one forecasting setting
# Dataset × Horizon
# Do NOT include Avg rows
# ==============================

# 2021随机种子
LPFM = np.array([
    # ETTh1: 336,720,1440,2160
    0.080, 0.069, 0.064, 0.074,

    # ETTh2
    0.209, 0.182, 0.176, 0.186,

    # ETTm1
    0.059, 0.082, 0.100, 0.099,

    # ETTm2
    0.130, 0.177, 0.237, 0.237,

    # Electricity
    0.301, 0.304, 0.333, 0.327,

    # Climate
    0.213, 0.234, 0.244, 0.250,

    # Traffic
    0.173, 0.191, 0.225
])


CycleNet = np.array([
    0.090, 0.097, 0.124, 0.185,
    0.217, 0.251, 0.368, 0.562,
    0.055, 0.077, 0.101, 0.108,
    0.122, 0.172, 0.238, 0.248,
    0.279, 0.319, 0.409, 0.441,
    0.272, 0.349, 0.468, 0.582,
    0.135, 0.152, 0.187
])


AutoCon = np.array([
    0.088, 0.085, 0.076, 0.078,
    0.228, 0.222, 0.196, 0.228,
    0.057, 0.078, 0.099, 0.102,
    0.127, 0.178, 0.251, 0.246,
    0.304, 0.322, 0.352, 0.405,
    0.268, 0.308, 0.335, 0.368,
    0.185, 0.205, 0.234
])


# ==============================
# 2. Average horizons within datasets, then combine ETT resolutions by station
# ==============================

SOURCE_NAMES = ("ETT station 1", "ETT station 2", "Electricity", "Climate", "Traffic")


def source_means(mse):
    mse = np.asarray(mse, dtype=float)
    if mse.shape != (27,) or not np.all(np.isfinite(mse)):
        raise ValueError("Expected 27 finite MSE values in dataset/horizon order.")

    # The first six datasets have four horizons each. Traffic has three.
    etth1, etth2, ettm1, ettm2, electricity, climate = mse[:24].reshape(6, 4).mean(axis=1)
    traffic = mse[24:].mean()
    return np.array([
        (etth1 + ettm1) / 2,
        (etth2 + ettm2) / 2,
        electricity,
        climate,
        traffic,
    ])



# ==============================
# 3. Two-sided exact Wilcoxon signed-rank test across five sources
# ==============================

def wilcoxon_test(model_a, model_b, name_a, name_b):
    # Input MSEs have three decimals. Remove only floating-point noise in the
    # aggregated differences so that equal magnitudes receive equal ranks.
    differences = np.round(source_means(model_a) - source_means(model_b), 12)
    nonzero = differences[differences != 0]
    ranks = rankdata(np.abs(nonzero), method="average")
    total_rank = ranks.sum()
    observed = min(ranks[nonzero > 0].sum(), ranks[nonzero < 0].sum())

    # Enumerate the conditional null distribution, including tied ranks.
    extreme = 0
    for signs in product((0, 1), repeat=len(nonzero)):
        positive = np.dot(signs, ranks)
        extreme += int(min(positive, total_rank - positive) <= observed)
    p_value = extreme / (2 ** len(nonzero))

    print(f"{name_a} vs {name_b} (sources = {len(differences)}, nonzero = {len(nonzero)})")
    for name, delta in zip(SOURCE_NAMES, differences):
        print(f"  {name:15s}  MSE difference = {delta:+.6f}")
    print(f"W = {observed:g}, two-sided p (unadjusted) = {p_value:.6f}\n")
    return observed, p_value


if __name__ == "__main__":
    wilcoxon_test(LPFM, CycleNet, "LPFM", "CycleNet")
    wilcoxon_test(LPFM, AutoCon, "LPFM", "AutoCon")



