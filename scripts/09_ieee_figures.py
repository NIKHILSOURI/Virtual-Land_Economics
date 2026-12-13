"""Figures for the IEEE-format paper: 3D price landscape and price-over-time chart."""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from matplotlib import cm

R = "D:/STUDY/RESEARCH WORKS/IIMB BAICONF"
OUT = R + "/paper/ieee"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8})

tiles = pd.read_csv(R + r"\data\processed\tiles_clean.csv")
full = pd.read_csv(R + r"\data\processed\full_dataset.csv", parse_dates=["timestamp"])
co = pd.read_csv(R + r"\results\ols_coefficients.csv").set_index("feature")["coefficient"]

t0 = full["timestamp"].min()
knot = (pd.Timestamp("2021-12-01") - t0).days / 365.25

def predict_price(x, y, date="2021-12-01"):
    plaza = tiles[tiles.tile_type == "plaza"][["x", "y"]].values
    road = tiles[tiles.tile_type == "road"][["x", "y"]].values
    pts = np.column_stack([x.ravel(), y.ravel()])
    d_c = np.hypot(pts[:, 0], pts[:, 1])
    d_p, _ = cKDTree(plaza).query(pts)
    d_r, _ = cKDTree(road).query(pts)
    t = (pd.Timestamp(date) - t0).days / 365.25
    pre, post = min(t, knot), max(0.0, t - knot)
    lp = (co["const"] + co["log_dist_to_center"] * np.log1p(d_c) + co["log_dist_to_plaza"] * np.log1p(d_p)
          + co["log_dist_to_road"] * np.log1p(d_r) + co["estate_size"] * 1.0
          + co["trend_pre_peak"] * pre + co["trend_post_peak"] * post)
    return np.expm1(lp).reshape(x.shape)

def fig_3d():
    d = full.copy()
    d["q"] = d.timestamp.dt.to_period("Q")
    d["rel"] = d.price_usd / d.groupby("q")["price_usd"].transform("median")
    B = 15
    d["bx"] = ((d.x + 150) // B).clip(0, 19).astype(int)
    d["by"] = ((d.y + 150) // B).clip(0, 19).astype(int)
    g = d.groupby(["bx", "by"]).agg(n=("rel", "size"), med=("rel", "median")).reset_index()
    g = g[g.n >= 8]
    xs = g.bx * B - 150; ys = g.by * B - 150; zs = np.minimum(g.med.values, 3.0)
    fig = plt.figure(figsize=(3.45, 2.75))
    ax = fig.add_subplot(111, projection="3d")
    norm = matplotlib.colors.Normalize(vmin=0.4, vmax=2.5)
    cols = cm.viridis(norm(np.clip(zs, 0.4, 2.5)))
    ax.bar3d(xs, ys, np.zeros(len(g)), B * 0.9, B * 0.9, zs, color=cols, shade=True, edgecolor="none")
    ax.set_xlabel("East-west position", labelpad=-8); ax.set_ylabel("North-south position", labelpad=-8)
    ax.set_zlabel("Relative price", labelpad=-7)
    ax.set_zlim(0, 3)
    ax.tick_params(axis="both", which="major", labelsize=6, pad=-4)
    ax.tick_params(axis="z", labelsize=6, pad=-2)
    ax.view_init(elev=30, azim=-48)
    fig.subplots_adjust(left=0.0, right=0.93, bottom=0.0, top=1.02)
    fig.savefig(OUT + "/fig_3d_landscape.png", dpi=300)
    plt.close(fig)
    print("blocks", len(g), "z range", zs.min(), zs.max(), "center block", g[(g.bx==10)&(g.by==10)].med.values)

def fig_time():
    m = full.set_index("timestamp")["price_usd"].resample("MS").median().dropna()
    fig, ax = plt.subplots(figsize=(3.45, 2.1))
    ax.plot(m.index, m.values, color="#2c7fb8", lw=1.3)
    ax.set_yscale("log")
    ax.axvspan(pd.Timestamp("2023-01-01"), m.index.max(), color="#cccccc", alpha=0.5, lw=0)
    ax.text(pd.Timestamp("2023-02-01"), 6000, "Test period", fontsize=7)
    pk = m.idxmax()
    ax.annotate(f"Peak: about {m.max()/1000:.0f}k USD", xy=(pk, m.max()), xytext=(pd.Timestamp("2019-01-01"), 9000),
                arrowprops=dict(arrowstyle="->", lw=0.7), fontsize=7)
    ax.set_ylabel("Median sale price (USD, log scale)"); ax.set_xlabel("Month of sale")
    ax.grid(alpha=0.3, lw=0.4)
    fig.tight_layout(pad=0.4)
    fig.savefig(OUT + r"\fig_time.png", dpi=300)
    plt.close(fig)
    print("peak", pk, m.max(), "latest", m.iloc[-6:].median())

def fig_3d_surface():
    """Model-estimated price for a typical plot, by distance to center and sale date."""
    dist = np.linspace(8, 200, 60)
    months = pd.date_range("2018-10-01", "2026-09-01", freq="MS")
    D, M = np.meshgrid(dist, np.arange(len(months)))
    Z = np.zeros_like(D)
    for k, dt in enumerate(months):
        t = (dt - t0).days / 365.25
        pre, post = min(t, knot), max(0.0, t - knot)
        lp = (co["const"] + co["log_dist_to_center"] * np.log1p(dist) + co["log_dist_to_plaza"] * np.log1p(28.0)
              + co["log_dist_to_road"] * np.log1p(4.0) + co["estate_size"] * 1.0 + co["district_owned"] * 1.0
              + co["trend_pre_peak"] * pre + co["trend_post_peak"] * post)
        Z[k, :] = np.expm1(lp) / 1000.0
    years = 2018.75 + M / 12.0
    fig = plt.figure(figsize=(3.45, 2.55))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(D, years, Z, cmap=cm.viridis, linewidth=0, antialiased=True, alpha=0.95, rstride=1, cstride=1)
    ax.set_xlabel("Distance to center", labelpad=-6); ax.set_ylabel("Year of sale", labelpad=-6)
    ax.set_zlabel("Price (USD thousand)", labelpad=-6)
    ax.tick_params(axis="both", which="major", labelsize=6, pad=-4); ax.tick_params(axis="z", labelsize=6, pad=-2)
    ax.set_yticks([2019, 2021, 2023, 2025]); ax.view_init(elev=26, azim=-128)
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.0, top=1.02)
    fig.savefig(OUT + "/fig_3d_surface.png", dpi=300)
    plt.close(fig)
    ctr = lambda d, y: float(np.expm1(co["const"] + co["log_dist_to_center"] * np.log1p(d) + co["log_dist_to_plaza"] * np.log1p(28.0)
              + co["log_dist_to_road"] * np.log1p(4.0) + co["estate_size"] + co["district_owned"]
              + co["trend_pre_peak"] * min((pd.Timestamp(y) - t0).days / 365.25, knot)
              + co["trend_post_peak"] * max(0.0, (pd.Timestamp(y) - t0).days / 365.25 - knot)))
    print("surface zmax", Z.max(), "est price d=10 Dec2021", ctr(10, "2021-12-01"), "d=100", ctr(100, "2021-12-01"),
          "d=10 Sep2026", ctr(10, "2026-09-01"))
    print("worked example: 100 vs 10 steps from center ->", 1 - (101 / 11) ** co["log_dist_to_center"],
          "| 10 vs 1 from road ->", 1 - (11 / 2) ** co["log_dist_to_road"])


if __name__ == "__main__":
    fig_3d(); fig_time(); fig_3d_surface()
