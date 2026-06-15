"""Compare v1 and v2 predictions against real WC scoreline distribution."""
import pandas as pd

# ── Real WC data (2006-2022) ─────────────────────────────────────────────────
real_df = pd.read_csv("data/raw/match_results.csv", parse_dates=["date"], encoding="utf-8")
real_df.columns = real_df.columns.str.lower()
real_df = real_df.dropna(subset=["home_score", "away_score"])
real_df["home_score"] = real_df["home_score"].astype(int)
real_df["away_score"] = real_df["away_score"].astype(int)

wc = real_df[
    (real_df["tournament"] == "FIFA World Cup") &
    (real_df["date"].dt.year >= 2006)
].copy()
wc["hi"] = wc[["home_score", "away_score"]].max(axis=1)
wc["lo"] = wc[["home_score", "away_score"]].min(axis=1)
wc["scoreline"] = wc["hi"].astype(str) + "-" + wc["lo"].astype(str)
real_counts = wc["scoreline"].value_counts()
real_total  = len(wc)

# ── V1 predictions ───────────────────────────────────────────────────────────
v1 = pd.read_csv("outputs/group_stage_predictions.csv")
v1["hi"] = v1[["predicted_score_a", "predicted_score_b"]].max(axis=1)
v1["lo"] = v1[["predicted_score_a", "predicted_score_b"]].min(axis=1)
v1["scoreline"] = v1["hi"].astype(str) + "-" + v1["lo"].astype(str)
v1_counts = v1["scoreline"].value_counts()
v1_total  = len(v1)

# ── V2 predictions ───────────────────────────────────────────────────────────
v2 = pd.read_csv("outputs/group_stage_predictions_v2.csv")
v2["hi"] = v2[["predicted_score_a", "predicted_score_b"]].max(axis=1)
v2["lo"] = v2[["predicted_score_a", "predicted_score_b"]].min(axis=1)
v2["scoreline"] = v2["hi"].astype(str) + "-" + v2["lo"].astype(str)
v2_counts = v2["scoreline"].value_counts()
v2_total  = len(v2)

# ── Side-by-side comparison ──────────────────────────────────────────────────
all_scores = sorted(
    set(real_counts.index) | set(v1_counts.index) | set(v2_counts.index),
    key=lambda s: (-real_counts.get(s, 0), s),
)

print(f"{'Score':<10} {'Real WC':>9}  {'V1 (single)':>11}  {'V2 (split)':>11}  {'V1 diff':>8}  {'V2 diff':>8}")
print("-" * 68)
for s in all_scores:
    real_pct = real_counts.get(s, 0) / real_total * 100
    v1_pct   = v1_counts.get(s, 0)   / v1_total  * 100
    v2_pct   = v2_counts.get(s, 0)   / v2_total  * 100
    if real_pct == 0 and v1_pct == 0 and v2_pct == 0:
        continue
    d1 = v1_pct - real_pct
    d2 = v2_pct - real_pct
    print(f"{s:<10} {real_pct:>8.1f}%  {v1_pct:>10.1f}%  {v2_pct:>10.1f}%  {d1:>+7.1f}%  {d2:>+7.1f}%")

print()
real_draw  = wc[wc["hi"] == wc["lo"]].shape[0] / real_total * 100
v1_draw    = v1[v1["hi"] == v1["lo"]].shape[0]  / v1_total  * 100
v2_draw    = v2[v2["hi"] == v2["lo"]].shape[0]  / v2_total  * 100
print(f"Draws:     Real WC {real_draw:.1f}%   V1 {v1_draw:.1f}%   V2 {v2_draw:.1f}%")

print()
wc["total"] = wc["home_score"] + wc["away_score"]
v1["total"] = v1["predicted_score_a"] + v1["predicted_score_b"]
v2["total"] = v2["predicted_score_a"] + v2["predicted_score_b"]
print(f"Avg goals: Real WC {wc['total'].mean():.2f}   V1 {v1['total'].mean():.2f}   V2 {v2['total'].mean():.2f}")

print()
print(f"Unique scorelines: Real WC {wc['scoreline'].nunique()}   V1 {v1['scoreline'].nunique()}   V2 {v2['scoreline'].nunique()}")

# ── xG comparison for selected matches ──────────────────────────────────────
print()
print("xG comparison for selected matches (V1 vs V2):")
print(f"{'Match':<45} {'V1 xG':>10}  {'V2 xG':>10}")
print("-" * 67)
v1_idx = v1.set_index(["team_a", "team_b"])
for _, row in v2.iterrows():
    key = (row["team_a"], row["team_b"])
    if key in v1_idx.index:
        r1 = v1_idx.loc[key]
        label = f"{row['team_a']} vs {row['team_b']}"
        xg_v1 = f"{r1['expected_goals_a']:.2f}-{r1['expected_goals_b']:.2f}"
        xg_v2 = f"{row['expected_goals_a']:.2f}-{row['expected_goals_b']:.2f}"
        print(f"  {label:<43} {xg_v1:>10}  {xg_v2:>10}")
