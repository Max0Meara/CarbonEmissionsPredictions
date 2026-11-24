from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, f1_score, PrecisionRecallDisplay, precision_score, recall_score, precision_recall_curve, average_precision_score
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "data/processed/hourly.csv", parse_dates=["period_utc"], index_col="period_utc")
ci = df["carbon_intensity"]
local = df.index.tz_convert("America/New_York") # convert timezone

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

# NOTE: Accuracy is misleading here as the tree's accuracy is 0.768. But A model that always predicts "dirty (0)" would score 6733 / 8676 = 0.776, which is higher.

# NOTE: The tree flags too many hours as clean (low precision, high recall).
# Recall 0.76: it catches about three quarters of the truly clean hours.
# Precision 0.49: when it predicts "clean," it's right about half the time.
# This comes from class_weight="balanced", which pushes the model to catch the rarer clean class even at the cost of false alarms.

FIG = ROOT / "figures"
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


# _________________________________

