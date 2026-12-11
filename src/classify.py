from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, f1_score, PrecisionRecallDisplay, precision_score, recall_score, precision_recall_curve, average_precision_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score)


ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "data/processed/hourly.csv", parse_dates=["period_utc"], index_col="period_utc")
ci = df["carbon_intensity"]
local = df.index.tz_convert("America/New_York") # convert timezone
issue_local = (local.tz_localize(None).normalize() - pd.Timedelta(days=1)
               + pd.Timedelta(hours=11)).tz_localize("America/New_York")
issue_utc = issue_local.tz_convert("UTC")

# Each time at noon "today", the model makes 24 predictions, one for each hour of tomorrow on the wether its a clean hour or dirty. 

# Features: all known by noon the day before.
# feat["ci_lag48"] = ci.shift(48) -> intensity at the same hour, 2 days earlier. I would do 1 day earlier but the day wouldnt be fully completed yet. (daily-ish patterns)
# feat["ci_lag168"] = ci.shift(168) -> intensity at the same hour, 1 week behind. (weekly patterns)
# feat["ci_mean24_lag48"] = ci.rolling(24).mean().shift(48) -> average intensity over the 24 hours leading up to and including the lag48 hour. So the window moves with the hour. Less noisy version of lag48 as often starting gas or nuclear plants can increase ci for a large jump for just one hour.
# feat["hour_sin"] = np.sin(2 * np.pi * local.hour / 24)
# feat["hour_cos"] = np.cos(2 * np.pi * local.hour / 24)
# feat["month_sin"] = np.sin(2 * np.pi * local.month / 12)
# feat["month_cos"] = np.cos(2 * np.pi * local.month / 12)
# feat["weekend"] = (local.dayofweek >= 5).astype(int) -> carbon intensity is generally lower on weekends than on weekdays
# feat["demand_forecast"] = df["demand_forecast"] -> energy demand, which does not include Carbon Intensity which we are trying to classify

# Issue with the time data: as its current encoding, model will see hour 23 and hour 0 and think they are 23 units apart when they are only 1 since it's a circle. The same will happen with monts 12 and 1.
# SOLUTIOIN: put them on a circle.
# Convert each hour to an angle: angle = 2π × hour / 24. One full day = 2π radians, the full circle, so each hour is 1/24 of the way around.
# Tehn we use the point’s coordinates on that circle as two features: cos(angle) and sin(angle).

# EX:
# Hour -> (cos,sin)
# 0 (midnight) -> (1.00, 0.00)
# 6 -> (0.00, 1.00)
# 12 (noon) -> (−1.00, 0.00)
# 23 -> (0.97, −0.26)

# this wont matter as much for the decision trees but since SVM and Naive Bayes use distances to predict points so the raw numbers would mess them up

feat = pd.DataFrame(index=df.index)
feat["hour_sin"] = np.sin(2 * np.pi * local.hour / 24)
feat["hour_cos"] = np.cos(2 * np.pi * local.hour / 24)
feat["month_sin"] = np.sin(2 * np.pi * local.month / 12)
feat["month_cos"] = np.cos(2 * np.pi * local.month / 12)
feat["weekend"] = (local.dayofweek >= 5).astype(int)
feat["demand_forecast"] = df["demand_forecast"]
for c in ["ne_temperature_2m", "ne_wind_speed_100m", "ne_shortwave_radiation"]:
    feat[c] = df[c]
feat["ci_lag48"] = ci.shift(48)
feat["ci_lag168"] = ci.shift(168)
feat["ci_mean24_lag48"] = ci.rolling(24).mean().shift(48)
feat["ci_at_issue"] = ci.reindex(issue_utc).to_numpy()
feat["ci_mean24_at_issue"] = ci.rolling(24).mean().reindex(issue_utc).to_numpy()

# Target: threshold from the training years only
is_train = df.index < "2025-01-01"
threshold = ci[is_train].quantile(0.25) # the 25th percentile of every hourly intensity value from 2023–2024.
# k = 6 profiles put typical hours around 210–290 g/kWh, so I'd guess somewhere around 220–235.


data = feat.assign(ci=ci, y=(ci < threshold).astype(int)).dropna()  # drops NaN-target hours too

tr, te = data[data.index < "2025-01-01"], data[data.index >= "2025-01-01"]
cols = feat.columns
X_tr, y_tr, X_te, y_te = tr[cols], tr["y"], te[cols], te["y"]
print(f"threshold {threshold:.0f} g/kWh | clean share train {y_tr.mean():.0%}, test {y_te.mean():.0%}")

# Baselines
for lag in ["ci_lag48", "ci_lag168"]:
    print(f"baseline {lag}: F1 = {f1_score(y_te, (te[lag] < threshold).astype(int)):.3f}")

# Model 1: decision tree
tree = DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=0).fit(X_tr, y_tr)
print(classification_report(y_te, tree.predict(X_te), digits=3))

# threshold 225 g/kWh | clean share train 25%, test 22%
# baseline ci_lag48: F1 = 0.471
# baseline ci_lag168: F1 = 0.435
#               precision    recall  f1-score   support

#            0      0.917     0.770     0.837      6733
#            1      0.488     0.758     0.594      1943

#     accuracy                          0.768      8676
#    macro avg      0.702     0.764     0.716      8676
# weighted avg      0.821     0.768     0.783      8676

# RESULTS:
# Baseline: same hour 1 week earlier	0.435
# Baseline: same hour 2 days earlier	0.471
# Decision tree	0.594

# Accuracy is misleading here as the tree's accuracy is 0.768. But A model that always predicts "dirty (0)" would score 6733 / 8676 = 0.776, which is higher.

# The tree flags too many hours as clean (low precision, high recall).
# Recall 0.76: it catches about three quarters of the truly clean hours.
# Precision 0.49: when it predicts "clean," it's right about half the time.

FIG = ROOT / "figures" / "models" / "comparison"
FIG.mkdir(exist_ok=True)

fig, ax = plt.subplots(figsize=(6, 5))

# Model curve: sweeps the decision threshold from 0 to 1
PrecisionRecallDisplay.from_estimator(tree, X_te, y_te, name="Decision tree", ax=ax)

# Baselines are hard yes/no rules, so each is a single point, not a curve
for lag, marker in [("ci_lag48", "o"), ("ci_lag168", "s")]:
    pred = (te[lag] < threshold).astype(int)
    ax.scatter(recall_score(y_te, pred), precision_score(y_te, pred),
               marker=marker, s=60, zorder=3, label=f"baseline: {lag}")

# Where the tree sits at its default 0.5 cutoff
pred = tree.predict(X_te)
ax.scatter(recall_score(y_te, pred), precision_score(y_te, pred),
           marker="*", s=200, c="black", zorder=3, label="tree @ 0.5")

# Random guessing scores precision equal to the clean share
ax.axhline(y_te.mean(), ls="--", c="gray", label=f"random ({y_te.mean():.0%} clean)")

ax.set_title("Clean-hour classifier: precision vs. recall (2025 test)")
ax.legend(loc="upper right", fontsize=8)
fig.tight_layout()
# fig.savefig(FIG / "precision_recall.png", dpi=150)

# Threshold Curve 
# At the end of each leaf node it's still a mix of classes so here we plot the threshold change and how that effects Recall and Precision
# By default it's 50 so if the leaf node has >50% clean class it predicts clean.
# At default it's catching about 76% of all clean hours (True positive and false negative)
# Moving left on the graph increases the threshold 
# with an increase threshold less training hours qualify as clean so fewer get labeled clean. So recall drops 
# Moving right drops the threshold so more are labeled clean (recall increases) and precision drops

#ci_lag48 baseline: "Predict tomorrow's hour is clean if that same hour 2 days ago was clean."
#ci_lag168 baseline: "Predict it's clean if that same hour one week ago was clean."

# graph has steap steps since it has finit number of leaves and not continous
# did this because data set is skewed around 22%

# but now I want to adjust this threshold but this was on test data so I'll instead use validation with train 2023 and 2024 for validation. I'm speciifcally targeting precision scores of 

# 1. Train on 2023, use 2024 for validation
fit, val = tr[tr.index < "2024-01-01"], tr[tr.index >= "2024-01-01"]
m = DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=0).fit(fit[cols], fit["y"])

# 2. Highest-recall threshold with validation precision in rage [0.70, 0.65, 0.60, 0.55]
val_proba = m.predict_proba(val[cols])[:, 1]
p, r, t = precision_recall_curve(val["y"], val_proba)
p, r = p[:-1], r[:-1]   # align with thresholds

print(f"validation AP: {average_precision_score(val['y'], val_proba):.3f}")
print(f"max validation precision: {p.max():.2f}")
for target in [0.70, 0.65, 0.60, 0.55]:
    ok = p >= target
    if ok.any():
        i = np.flatnonzero(ok)[r[ok].argmax()]
        print(f"target {target:.2f}: threshold {t[i]:.2f}, recall {r[i]:.2f}")
    else:
        print(f"target {target:.2f}: not reachable")

TARGET = 0.60   # set after reading the output above
ok = p >= TARGET
best_t = t[np.flatnonzero(ok)[r[ok].argmax()]]

# 3. Retrain on all of 2023-24, apply that threshold to 2025 once
pred = (tree.predict_proba(X_te)[:, 1] >= best_t).astype(int)
print(classification_report(y_te, pred, digits=3))

# validation AP: 0.555
# max validation precision: 0.69
# target 0.70: not reachable
# target 0.65: threshold 0.88, recall 0.35
# target 0.60: threshold 0.82, recall 0.44
# target 0.55: threshold 0.48, recall 0.73
#               precision    recall  f1-score   support

#            0      0.840     0.925     0.881      6733
#            1      0.601     0.389     0.472      1943

#     accuracy                          0.805      8676
#    macro avg      0.720     0.657     0.676      8676
# weighted avg      0.786     0.805     0.789      8676

# Precision came out almost exactly on target. Recall fell a bit, probably because 2025 had fewer clean hours (22% vs. 25%), so there were fewer to find.

# targeted 70% precision, but the validation maximum was 69%, so I chose 60% (threshold 0.82, selected on 2024). On 2025 the model kept 60.1% precision at 38.9% recall."

# I'm choosing 60% precision and 39% recall as the primary goal is to ensure actions taken to reduce emissions are accurate. More false positives lead to financial waste and increase in carbon emmisions and intensity because if an hour is labeled clean some source could increase their demand to meet supply but if it's incorect then it may need fuel plants to burn more carbon to make up the difference


# ---------- Naive Bayes ----------
from sklearn.naive_bayes import GaussianNB


def pick_threshold(scores, y_true, target):
    """Highest-recall threshold whose precision on validation data is >= target."""
    p, r, t = precision_recall_curve(y_true, scores)
    p, r = p[:-1], r[:-1]  # align with thresholds
    ok = p >= target
    if not ok.any():
        raise ValueError(f"precision {target:.2f} not reachable (max {p.max():.2f}); lower TARGET")
    i = np.flatnonzero(ok)[r[ok].argmax()]
    return t[i], p[i], r[i]


# 1. Train on 2023, choose the threshold on 2024 (validation)
nb_val = GaussianNB().fit(fit[cols], fit["y"])
val_scores = nb_val.predict_proba(val[cols])[:, 1]
nb_t, vp, vr = pick_threshold(val_scores, val["y"], TARGET)
print("NAIVE BAYES: \n")
print(f"\nNaive Bayes | validation AP {average_precision_score(val['y'], val_scores):.3f} | "
      f"threshold {nb_t:.4f}: val precision {vp:.2f}, recall {vr:.2f}")

# 2. Retrain on 2023-24, evaluate once on 2025
nb = GaussianNB().fit(X_tr, y_tr)
nb_scores = nb.predict_proba(X_te)[:, 1]
print(f"Naive Bayes test AP: {average_precision_score(y_te, nb_scores):.3f}")
print("default threshold (0.5):")
print(classification_report(y_te, nb.predict(X_te), digits=3))
print(f"tuned threshold ({nb_t:.4f}):")
print(classification_report(y_te, (nb_scores >= nb_t).astype(int), digits=3))

# Naive Bayes | validation AP 0.744 | threshold 0.2851: val precision 0.60, recall 0.88
# Naive Bayes test AP: 0.633
# default threshold (0.5):
#               precision    recall  f1-score   support

#            0      0.915     0.813     0.861      6733
#            1      0.533     0.738     0.619      1943

#     accuracy                          0.796      8676
#    macro avg      0.724     0.776     0.740      8676
# weighted avg      0.829     0.796     0.807      8676

#         Model | Test AP | Precision at 0.5 | Recall at 0.5
# Decision tree	| 0.57    | 0.488            | 0.758
# Naive Bayes   | 0.633   | 0.533            | 0.738

# tuned threshold (0.2851):
#               precision    recall  f1-score   support

#            0      0.929     0.748     0.829      6733
#            1      0.479     0.802     0.599      1943

#     accuracy                          0.760      8676
#    macro avg      0.704     0.775     0.714      8676
# weighted avg      0.828     0.760     0.777      8676

# The goal of tuning was 60% precision. The tuned model gave 47.9%, which misses the target and is worse than the untuned 0.5 model. It traded precision for recall

#                       precision    recall
# tuned decision tree:  0.601     0.389
# tuned NB :            0.479     0.802


# 	                | Validation (2024) |	Test (2025)
# AP	                        | 0.744	| 0.633
# Precision at tuned threshold	| 0.60	| 0.479

# NB found 2024 easy (validation AP 0.744). On 2024, it could lower the cutoff to 0.285 and still hit 60% precision, which bought extra recall for free. 2025 was harder, so the same low cutoff let in many more false "clean" calls. The tuning was correct for 2024, but 2024 wasn't representative of 2025.

# At the default, NB beats the tree with higher precision at about the same recall, and a higher AP overall. Correlated features can cause the same evidence to get over counted and NB becomes overconfident

# The three lag features (ci_lag48, ci_lag168, ci_mean24_lag48) are strongly correlated, so that assumption is clearly broken.

# Learned:
# 1. A model can perform well even when its probabilities are wrong. (strongly correlated)
# 2. A threshold chosen in one year didn't hold up in the next.


# ---------- SVM  ----------
from sklearn.svm import LinearSVC

svm = make_pipeline(StandardScaler(), LinearSVC(class_weight="balanced", random_state=0)).fit(X_tr, y_tr)
svm_scores = svm.decision_function(X_te)
print(f"\nLinear SVM test AP: {average_precision_score(y_te, svm_scores):.3f}")
print(classification_report(y_te, svm.predict(X_te), digits=3))

# Linear SVM test AP: 0.726
#               precision    recall  f1-score   support

#            0      0.953     0.767     0.850      6733
#            1      0.518     0.869     0.649      1943

#     accuracy                          0.790      8676
#    macro avg      0.736     0.818     0.750      8676
# weighted avg      0.856     0.790     0.805      8676

# Learned:
# a straight-line decision boundary (on scaled features) captured more signal than either nonlinear model. That suggests the relationship is mostly additive.


#        Model	                | Test AP |	Precision |	Recall | F1
# Persistence baseline (lag48)	|   -     | 0.47. | 0.47  | 0.471
# Decision tree (depth 6)       |	0.570 |	0.488 |	0.758 |	0.594
# Tuned Decision tree           | 0.555   | 0.601 | 0.389 | 0.472 
# Naive Bayes default           | 0.633   |	0.533 |	0.738 |	0.619
# Linear SVM                    |	0.726 |	0.518 |	0.869 |	0.649
# 

# ---------- XGBoost ----------
from xgboost import XGBClassifier

pos_weight = (y_tr == 0).sum() / (y_tr == 1).sum()   # ~3: counts each clean hour ~3x, like class_weight="balanced"
params = dict(max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
              scale_pos_weight=pos_weight, eval_metric="aucpr", random_state=0)

# 1 Train on 2023, use 2024 to decide how many trees (stop when validation AP stops improving)
xgb_val = XGBClassifier(n_estimators=2000, early_stopping_rounds=50, **params)
xgb_val.fit(fit[cols], fit["y"], eval_set=[(val[cols], val["y"])], verbose=False)
n_trees = xgb_val.best_iteration + 1
print(f"\nXGBoost | best number of trees on 2024 validation: {n_trees} "
      f"(val AP {average_precision_score(val['y'], xgb_val.predict_proba(val[cols])[:, 1]):.3f})")

# 2 Retrain on 2023-24 with that many trees, evaluate once on 2025
xgb = XGBClassifier(n_estimators=n_trees, **params).fit(X_tr, y_tr)
xgb_scores = xgb.predict_proba(X_te)[:, 1]
print(f"XGBoost test AP: {average_precision_score(y_te, xgb_scores):.3f}")
print(classification_report(y_te, xgb.predict(X_te), digits=3))
print(pd.Series(xgb.feature_importances_, index=cols).sort_values(ascending=False).round(3))



# ---------- MLP  ----------
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_mlp(hidden, alpha):
    return make_pipeline(StandardScaler(),
                         MLPClassifier(hidden_layer_sizes=hidden, alpha=alpha, max_iter=300,
                                       learning_rate_init=1e-3, random_state=0))


# Pick the architecture on 2024 validation (train on 2023)
configs = [((16,), 1e-3), ((32, 16), 1e-3), ((32, 16), 1e-2), ((64, 32), 1e-2)]
results = {}
for hidden, alpha in configs:
    m = make_mlp(hidden, alpha).fit(fit[cols], fit["y"])
    results[(hidden, alpha)] = average_precision_score(val["y"], m.predict_proba(val[cols])[:, 1])
    print(f"MLP hidden={hidden}, alpha={alpha}: val AP {results[(hidden, alpha)]:.3f}")
best_hidden, best_alpha = max(results, key=results.get)

# Retrain the best one on 2023-24, evaluate once on 2025
mlp = make_mlp(best_hidden, best_alpha).fit(X_tr, y_tr)
mlp_scores = mlp.predict_proba(X_te)[:, 1]
print(f"\nMLP {best_hidden}, alpha={best_alpha} | test AP: {average_precision_score(y_te, mlp_scores):.3f}")
print(classification_report(y_te, mlp.predict(X_te), digits=3))

# ---------- Plotting ----------


ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures" / "models" / "comparison"
FIG.mkdir(exist_ok=True)


models = {
    "Decision tree": (tree.predict_proba(X_te)[:, 1], tree.predict(X_te),
                      (tree.predict_proba(X_te)[:, 1] >= best_t).astype(int)),
    "Naive Bayes": (nb_scores, nb.predict(X_te), (nb_scores >= nb_t).astype(int)),
    "Linear SVM": (svm.decision_function(X_te), svm.predict(X_te), None),
    "XGBoost": (xgb_scores, xgb.predict(X_te), None),
    "MLP": (mlp_scores, mlp.predict(X_te), None),
}
baselines = {
    "Baseline: 2 days earlier": (te["ci_lag48"] < threshold).astype(int),
    "Baseline: 1 week earlier": (te["ci_lag168"] < threshold).astype(int),
}
colors = dict(zip(models, ["tab:green", "tab:purple", "tab:red", "tab:blue", "tab:orange"]))


def metrics(pred):
    return {"Precision": precision_score(y_te, pred), "Recall": recall_score(y_te, pred),
            "F1": f1_score(y_te, pred)}


# Summary table (also saved for the README)
rows = []
for name, (scores, default, tuned) in models.items():
    rows.append({"Model": name, "AP": average_precision_score(y_te, scores), **metrics(default)})
    if tuned is not None:
        rows.append({"Model": f"{name} (tuned)", "AP": float("nan"), **metrics(tuned)})
for name, pred in baselines.items():
    rows.append({"Model": name, "AP": float("nan"), **metrics(pred)})
summary = pd.DataFrame(rows).set_index("Model").round(3)
print("\n", summary)
summary.to_csv(FIG / "model_comparison.csv")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1, 1.2]})

# Panel 1 precision-recall curves, with each model's operating points marked
for name, (scores, default, tuned) in models.items():
    p, r, _ = precision_recall_curve(y_te, scores)
    ax1.step(r, p, where="post", color=colors[name],
             label=f"{name} (AP = {average_precision_score(y_te, scores):.2f})")
    m = metrics(default)
    ax1.scatter(m["Recall"], m["Precision"], marker="*", s=220, color=colors[name],
                edgecolor="black", zorder=4)
    if tuned is not None:
        m = metrics(tuned)
        ax1.scatter(m["Recall"], m["Precision"], marker="D", s=70, color=colors[name],
                    edgecolor="black", zorder=4)
for (name, pred), marker in zip(baselines.items(), ["o", "s"]):
    m = metrics(pred)
    ax1.scatter(m["Recall"], m["Precision"], marker=marker, s=70, color="gray",
                edgecolor="black", zorder=4, label=name)
ax1.axhline(y_te.mean(), ls="--", c="gray", lw=1, label=f"Random ({y_te.mean():.0%} clean)")
# Legend-only entries explaining the markers
ax1.scatter([], [], marker="*", s=150, c="white", edgecolor="black", label="Default cutoff")
ax1.scatter([], [], marker="D", s=50, c="white", edgecolor="black", label="Tuned cutoff (chosen on 2024)")
ax1.set_xlabel("Recall (share of clean hours caught)")
ax1.set_ylabel("Precision (share of 'clean' calls correct)")
ax1.set_title("Precision vs. recall on 2025 test set")
ax1.set_xlim(0, 1.02); ax1.set_ylim(0, 1.02)
ax1.legend(fontsize=7.5, loc="upper right")

# Panel 2 grouped bars for the headline metrics at the default cutoff
names = list(models) + list(baselines)
metric_names = ["AP", "Precision", "Recall", "F1"]
bar_colors = [colors.get(n, "lightgray") for n in names]
width = 0.8 / len(names)
x = np.arange(len(metric_names))
for i, name in enumerate(names):
    vals = summary.loc[name, metric_names].to_numpy(dtype=float)
    bars = ax2.bar(x + (i - (len(names) - 1) / 2) * width, np.nan_to_num(vals), width,
                   color=bar_colors[i], edgecolor="black", lw=0.5, label=name,
                   hatch="//" if name in baselines else None)
    for b, v in zip(bars, vals):
        if not np.isnan(v):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=6.5)
ax2.axhline(y_te.mean(), ls="--", c="gray", lw=1)
ax2.set_xticks(x, metric_names)
ax2.set_ylim(0, 1.05)
ax2.set_ylabel("Score (clean class)")
ax2.set_title("Headline metrics at default cutoff (AP not defined for fixed-rule baselines)")
ax2.legend(fontsize=7.5, loc="upper left")

fig.suptitle("Clean-hour classifiers vs. persistence baselines", fontsize=13)
fig.tight_layout()
fig.savefig(FIG / "model_comparison.png", dpi=150)
print(f"saved {FIG / 'model_comparison.png'} and model_comparison.csv")