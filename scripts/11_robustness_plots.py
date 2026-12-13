"""Robustness: (a) plot-clustered OLS standard errors; (b) clustering/SAR on one sale per plot."""
import sys, warnings
import numpy as np, pandas as pd, statsmodels.api as sm
from libpysal.weights import KNN
from esda.moran import Moran
from spreg import ML_Lag
sys.path.insert(0, "scripts")
warnings.filterwarnings("ignore")
from importlib import import_module
m4 = import_module("04_models_classical")

tr = pd.read_csv("data/processed/train_indexed.csv")
X, y, names = m4.prep_features(tr)
Xc = sm.add_constant(X)
ols = sm.OLS(y, Xc).fit()
cl = sm.OLS(y, Xc).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(tr["tokenId"])[0]})
rows = []
for f in ["log_dist_to_center", "log_dist_to_road", "log_dist_to_plaza"]:
    rows.append(dict(feature=f, coef=ols.params[f], se_ols=ols.bse[f], se_cluster=cl.bse[f],
                     lo=cl.params[f] - 1.96 * cl.bse[f], hi=cl.params[f] + 1.96 * cl.bse[f]))
cdf = pd.DataFrame(rows); print(cdf.round(4).to_string()); cdf.to_csv("results/clustered_se.csv", index=False)
print("train sales", len(tr), "plots", tr.tokenId.nunique())

# one sale per plot, repeated draws
res = []
for seed in range(5):
    s = tr.sample(frac=1, random_state=seed).drop_duplicates("tokenId").reset_index(drop=True)
    Xs, ys, nm = m4.prep_features(s)
    w = KNN.from_array(s[["x", "y"]].values, k=8); w.transform = "r"
    o = sm.OLS(ys, sm.add_constant(Xs)).fit()
    sar = ML_Lag(ys.reshape(-1, 1), Xs.values, w=w)
    res.append(dict(seed=seed, n=len(s), moran_raw=Moran(ys, w, permutations=0).I,
                    moran_ols=Moran(o.resid, w, permutations=0).I,
                    moran_sar=Moran(ys - sar.predy.flatten(), w, permutations=0).I, rho=sar.rho))
r = pd.DataFrame(res); print(r.round(3).to_string()); print(r.mean().round(3).to_string())
r.to_csv("results/one_sale_per_plot.csv", index=False)
