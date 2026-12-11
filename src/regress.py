"""Day-ahead carbon-intensity regression (main model).

At noon on day t, predict New England's carbon intensity (gCO2/kWh) for every
hour of day t+1, using only information available at that time.

Models:
  - Persistence baselines (copy a known past value)
  - Ridge regression (linear reference)
  - MLP regressor: hyperparameter search on 2024 validation with time-respecting
    early stopping, then a 5-seed ensemble retrained on 2023-24 and tested on 2025

Outputs (figures/):
  regression_results.csv     MAE / RMSE for every model on the 2025 test year
  mlp_reg_search.csv         every MLP config ranked by validation MAE
  regression_week.png        predicted vs. actual for a typical week and the dirtiest week
  regression_error_month.png MAE by month for each model
  regression_scatter.png     predicted vs. actual for every 2025 hour

Run from anywhere:  python3 src/regress.py
Runtime: roughly 5-20 minutes, mostly the MLP search (uses all CPU cores).
"""
import itertools
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "hourly.csv"
FIG = ROOT / "figures" / "models" / "regression"
TZ = "America/New_York"
TRAIN_END, FIT_END = "2025-01-01", "2024-01-01"   # train 2023-24, test 2025; validation = 2024

# MLP search grid
HIDDEN = [(32,), (64,), (32, 16), (64, 32), (128, 64), (128, 64, 32)]
ALPHA = [1e-4, 1e-3, 1e-2, 1e-1]
LR = [1e-3, 3e-4]
SEEDS = [0, 1, 2, 3, 4]
MAX_EPOCHS, PATIENCE = 300, 20


# ---------------------------------------------------------------- features
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Every feature is known by noon the day before the target hour.

    The index must be a complete hourly UTC range (build_dataset.py guarantees
    this), so shift(n) means exactly n hours earlier.
    """
    ci = df["carbon_intensity"]
    local = df.index.tz_convert(TZ)
    feat = pd.DataFrame(index=df.index)

    # Calendar: cyclic encodings so 23:00/00:00 and Dec/Jan are neighbors
    feat["hour_sin"] = np.sin(2 * np.pi * local.hour / 24)
    feat["hour_cos"] = np.cos(2 * np.pi * local.hour / 24)
    feat["month_sin"] = np.sin(2 * np.pi * local.month / 12)
    feat["month_cos"] = np.cos(2 * np.pi * local.month / 12)
    feat["weekend"] = (local.dayofweek >= 5).astype(int)

    # Published the day before: ISO-NE's demand forecast
    feat["demand_forecast"] = df["demand_forecast"]

    # Weather. Observed values stand in for a day-ahead weather forecast (a stated limitation).
    for c in ["ne_temperature_2m", "ne_wind_speed_100m", "ne_shortwave_radiation", "ne_cloud_cover"]:
        feat[c] = df[c]

    # Same-hour lags (>= 48 h, so known at issue time for every target hour)
    feat["ci_lag48"] = ci.shift(48)
    feat["ci_lag168"] = ci.shift(168)
    feat["ci_mean24_lag48"] = ci.rolling(24).mean().shift(48)

    # Latest values at the forecast issue time: 11 am local, the day before the target
    issue_local = (local.tz_localize(None).normalize() - pd.Timedelta(days=1)
                   + pd.Timedelta(hours=11)).tz_localize(TZ)
    issue_utc = issue_local.tz_convert("UTC")
    at_issue = lambda s: s.reindex(issue_utc).to_numpy()  # noqa: E731

    feat["ci_at_issue"] = at_issue(ci)
    feat["ci_mean24_at_issue"] = at_issue(ci.rolling(24).mean())

    # Fuel mix and imports as of issue time (24-h averages). Same-hour generation
    # would be target leakage: carbon intensity is computed from it.
    gen = df.filter(like="gen_").clip(lower=0)
    share = gen.div(gen.sum(axis=1), axis=0).rolling(24).mean()
    for fuel in ["NUC", "NG", "OIL", "WAT", "WND"]:
        feat[f"share_{fuel}_at_issue"] = at_issue(share[f"gen_{fuel}"])
    feat["net_imports_at_issue"] = at_issue((-df["net_interchange"]).rolling(24).mean())
    return feat


# ---------------------------------------------------------------- MLP helpers
def train_mlp(hidden, alpha, lr, seed, X, y, epochs=None, X_val=None, y_val=None):
    """Train one epoch at a time with partial_fit.

    With validation data: early-stop on validation MAE and return (best MAE, best epoch, curve).
    Without: train for a fixed number of epochs and return the model.
    X and y must already be scaled.
    """
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    m = MLPRegressor(hidden_layer_sizes=hidden, alpha=alpha, learning_rate_init=lr,
                     batch_size=256, random_state=seed)
    if X_val is None:
        for _ in range(epochs):
            m.partial_fit(X, y)
        return m
    best, best_epoch, curve = np.inf, 0, []
    for epoch in range(1, MAX_EPOCHS + 1):
        m.partial_fit(X, y)
        mae = np.mean(np.abs(m.predict(X_val) - y_val))
        curve.append(mae)
        if mae < best:
            best, best_epoch = mae, epoch
        elif epoch - best_epoch >= PATIENCE:
            break
    return best, best_epoch, curve


def search_job(hidden, alpha, lr, seed, Xf, yf, Xv, yv):
    best, epoch, curve = train_mlp(hidden, alpha, lr, seed, Xf, yf, X_val=Xv, y_val=yv)
    return {"hidden": str(hidden), "alpha": alpha, "lr": lr, "seed": seed,
            "val_mae_scaled": best, "best_epoch": epoch, "curve": curve}


def parse_hidden(s: str) -> tuple:
    return tuple(int(x) for x in s.strip("()").split(",") if x.strip())


# ---------------------------------------------------------------- main
def main() -> None:
    FIG.mkdir(exist_ok=True)
    df = pd.read_csv(DATA, parse_dates=["period_utc"], index_col="period_utc")
    feat = build_features(df)
    cols = list(feat.columns)

    # Drop rows with any missing feature or target (first week of lags, flagged hours)
    data = feat.assign(ci=df["carbon_intensity"]).dropna()
    tr, te = data[data.index < TRAIN_END], data[data.index >= TRAIN_END]
    fit, val = tr[tr.index < FIT_END], tr[tr.index >= FIT_END]
    print(f"{len(cols)} features | train {len(tr):,} h (fit {len(fit):,} + val {len(val):,}) | test {len(te):,} h")

    preds = {
        "Baseline: same hour 2 days earlier": te["ci_lag48"].to_numpy(),
        "Baseline: latest value at issue": te["ci_at_issue"].to_numpy(),
        "Ridge regression": make_pipeline(StandardScaler(), Ridge(alpha=1.0))
                            .fit(tr[cols], tr["ci"]).predict(te[cols]),
    }

    # --- MLP search train on 2023, early-stop and score on 2024 ---
    xs = StandardScaler().fit(fit[cols])
    ys = StandardScaler().fit(fit[["ci"]])
    Xf, Xv = xs.transform(fit[cols]), xs.transform(val[cols])
    yf, yv = ys.transform(fit[["ci"]]).ravel(), ys.transform(val[["ci"]]).ravel()

    grid = list(itertools.product(HIDDEN, ALPHA, LR, SEEDS))
    print(f"\nMLP search: {len(grid)} runs ({len(grid) // len(SEEDS)} configs x {len(SEEDS)} seeds)")
    t0 = time.time()
    runs = Parallel(n_jobs=-1, verbose=10)(
        delayed(search_job)(h, a, lr, s, Xf, yf, Xv, yv) for h, a, lr, s in grid)
    print(f"search took {(time.time() - t0) / 60:.1f} min")

    res = pd.DataFrame([{k: v for k, v in r.items() if k != "curve"} for r in runs])
    res["val_mae"] = res["val_mae_scaled"] * ys.scale_[0]   # back to g/kWh
    search = (res.groupby(["hidden", "alpha", "lr"])
              .agg(val_mae=("val_mae", "mean"), val_mae_std=("val_mae", "std"),
                   epochs=("best_epoch", "median"))
              .sort_values("val_mae"))
    search.round(3).to_csv(FIG / "mlp_reg_search.csv")
    print(search.head(10).round(2))

    (best_h, best_a, best_lr), best = search.index[0], search.iloc[0]
    hidden, n_epochs = parse_hidden(best_h), int(best["epochs"])
    print(f"\nbest: hidden={hidden}, alpha={best_a}, lr={best_lr} | "
          f"val MAE {best.val_mae:.1f} ± {best.val_mae_std:.1f} g/kWh | {n_epochs} epochs")

    # --- Final MLP: retrain on 2023-24 with each seed, average the seeds ---
    xs_full = StandardScaler().fit(tr[cols])
    ys_full = StandardScaler().fit(tr[["ci"]])
    Xtr = xs_full.transform(tr[cols])
    ytr = ys_full.transform(tr[["ci"]]).ravel()
    Xte = xs_full.transform(te[cols])
    seed_preds = []
    for s in SEEDS:
        m = train_mlp(hidden, best_a, best_lr, s, Xtr, ytr, epochs=n_epochs)
        p = ys_full.inverse_transform(m.predict(Xte).reshape(-1, 1)).ravel()
        seed_preds.append(p)
        print(f"  seed {s}: test MAE {mean_absolute_error(te['ci'], p):.1f}")
    preds["MLP (5-seed ensemble)"] = np.mean(seed_preds, axis=0)

    # --- Results table ---
    y_true = te["ci"].to_numpy()
    rows = []
    for name, p in preds.items():
        err = p - y_true
        rows.append({"Model": name, "MAE": np.mean(np.abs(err)), "RMSE": np.sqrt(np.mean(err ** 2)),
                     "Bias": np.mean(err)})
    results = pd.DataFrame(rows).set_index("Model").round(1)
    results.to_csv(FIG / "regression_results.csv")
    print("\n2025 test set (g/kWh)\n", results)

    # Spike days being the dirtiest 2% of test days by daily mean (failure-case check)
    te_local_date = te.index.tz_convert(TZ).date
    daily = pd.Series(y_true, index=te.index).groupby(te_local_date).mean()
    spike_days = set(daily[daily >= daily.quantile(0.98)].index)
    is_spike = np.array([d in spike_days for d in te_local_date])
    print(f"\nMAE on the {len(spike_days)} dirtiest test days vs. all other days:")
    for name, p in preds.items():
        print(f"  {name:<36} spike {np.mean(np.abs(p - y_true)[is_spike]):6.1f} | "
              f"normal {np.mean(np.abs(p - y_true)[~is_spike]):6.1f}")

    plot_weeks(te, y_true, preds, daily)
    plot_error_by_month(te, y_true, preds)
    plot_scatter(y_true, preds["MLP (5-seed ensemble)"])
    print(f"\nfigures and tables saved to {FIG}/")

    plot_full_year(te, y_true, preds, "MLP (5-seed ensemble)") # plot the full year


# ---------------------------------------------------------------- figures
COLORS = {"Baseline: same hour 2 days earlier": "gray", "Baseline: latest value at issue": "silver",
          "Ridge regression": "tab:red", "MLP (5-seed ensemble)": "tab:blue"}


def plot_weeks(te, y_true, preds, daily):
    local = te.index.tz_convert(TZ)
    dirtiest = pd.Timestamp(daily.idxmax())
    typical = pd.Timestamp(daily.index[np.argmin(np.abs(daily - daily.median()))])
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharey=True)
    for ax, center, title in [(axes[0], typical, "Typical week"), (axes[1], dirtiest, "Week with the dirtiest day")]:
        mask = (local.tz_localize(None) >= center - pd.Timedelta(days=3)) & \
               (local.tz_localize(None) < center + pd.Timedelta(days=4))
        x = local[mask]
        ax.plot(x, y_true[mask], c="black", lw=2, label="Actual")
        for name in ["Ridge regression", "MLP (5-seed ensemble)", "Baseline: same hour 2 days earlier"]:
            ax.plot(x, preds[name][mask], c=COLORS[name], lw=1.2,
                    ls="--" if name.startswith("Baseline") else "-", label=name)
        ax.set_title(f"{title} (centered on {center:%b %d, %Y})")
        ax.set_ylabel("gCO₂/kWh")
    axes[0].legend(fontsize=8, ncol=4, loc="upper left")
    axes[1].set_xlabel("local time")
    fig.tight_layout()
    fig.savefig(FIG / "regression_week.png", dpi=150)


def plot_error_by_month(te, y_true, preds):
    month = te.index.tz_convert(TZ).month
    mae = pd.DataFrame({n: pd.Series(np.abs(p - y_true)).groupby(month).mean().to_numpy()
                        for n, p in preds.items()}, index=sorted(set(month)))
    ax = mae.plot(kind="bar", figsize=(10, 4), color=[COLORS[c] for c in mae.columns], width=0.8)
    ax.set_xlabel("month (2025)"); ax.set_ylabel("MAE (gCO₂/kWh)")
    ax.set_title("Forecast error by month")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG / "regression_error_month.png", dpi=150)


def plot_scatter(y_true, pred):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_true, pred, s=3, alpha=0.3)
    lo, hi = np.min(y_true), np.max(y_true)
    ax.plot([lo, hi], [lo, hi], c="black", lw=1, label="perfect forecast")
    ax.set_xlabel("actual gCO₂/kWh"); ax.set_ylabel("predicted gCO₂/kWh")
    ax.set_title("MLP: predicted vs. actual (every 2025 hour)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "regression_scatter.png", dpi=150)

def plot_full_year(te, y_true, preds, mlp_name):
    """Whole 2025 test year: a static daily-mean chart plus an interactive hourly chart."""
    import plotly.graph_objects as go
    from matplotlib.colors import to_hex   # plotly needs hex, not matplotlib names like "tab:red"

    local = te.index.tz_convert(TZ).tz_localize(None)   # local wall-clock time for the x-axis
    show = ["Baseline: same hour 2 days earlier", "Ridge regression", mlp_name]

    # 1. Static PNG: daily means (8,760 hourly points would be an unreadable smear)
    daily = pd.DataFrame({"Actual": y_true, **{n: preds[n] for n in show}}, index=local).resample("D").mean()
    fig, ax = plt.subplots(figsize=(14, 4.5))
    ax.plot(daily.index, daily["Actual"], c="black", lw=1.8, label="Actual")
    for n in show:
        ax.plot(daily.index, daily[n], c=COLORS[n], lw=1.1,
                ls="--" if n.startswith("Baseline") else "-", label=n)
    ax.set_ylabel("daily mean gCO₂/kWh")
    ax.set_title("2025 test year: daily mean carbon intensity, actual vs. forecasts")
    ax.legend(fontsize=8, ncol=4, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "regression_full_year.png", dpi=150)

    # 2. Interactive HTML: every hour, with zoom and a range slider
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=local, y=y_true, name="Actual", line=dict(color="black", width=1.5)))
    for n in show:
        fig.add_trace(go.Scattergl(
            x=local, y=preds[n], name=n,
            line=dict(color=to_hex(COLORS[n]), width=1, dash="dash" if n.startswith("Baseline") else "solid"),
            visible="legendonly" if n.startswith("Baseline") else True))   # baseline off by default; click to show
    fig.update_layout(title="2025 test year: hourly carbon intensity, actual vs. forecasts",
                      yaxis_title="gCO₂/kWh", hovermode="x unified", template="plotly_white")
    fig.update_xaxes(rangeslider_visible=True)
    fig.write_html(FIG / "regression_full_year.html", include_plotlyjs="cdn")   # loads plotly from the web: much smaller file


if __name__ == "__main__":
    main()