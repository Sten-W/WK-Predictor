"""Compare predicted 2026 scoreline distribution against real WC history."""
import pandas as pd
import numpy as np

# ── Real WC data (2006-2022, 320 matches) ───────────────────────────────────
real_df = pd.read_csv('data/raw/match_results.csv', parse_dates=['date'], encoding='utf-8')
real_df.columns = real_df.columns.str.lower()
real_df = real_df.dropna(subset=['home_score', 'away_score'])
real_df['home_score'] = real_df['home_score'].astype(int)
real_df['away_score'] = real_df['away_score'].astype(int)
wc = real_df[
    (real_df['tournament'] == 'FIFA World Cup') &
    (real_df['date'].dt.year >= 2006)
].copy()
wc['hi'] = wc[['home_score','away_score']].max(axis=1)
wc['lo'] = wc[['home_score','away_score']].min(axis=1)
wc['scoreline'] = wc['hi'].astype(str) + '-' + wc['lo'].astype(str)
real_counts = wc['scoreline'].value_counts()
real_total  = len(wc)

# ── Our 2026 predictions ─────────────────────────────────────────────────────
pred = pd.read_csv('outputs/group_stage_predictions.csv')
pred['hi'] = pred[['predicted_score_a','predicted_score_b']].max(axis=1)
pred['lo'] = pred[['predicted_score_a','predicted_score_b']].min(axis=1)
pred['scoreline'] = pred['hi'].astype(str) + '-' + pred['lo'].astype(str)
pred_counts = pred['scoreline'].value_counts()
pred_total  = len(pred)

# ── Side-by-side comparison ──────────────────────────────────────────────────
all_scores = sorted(
    set(real_counts.index) | set(pred_counts.index),
    key=lambda s: (-real_counts.get(s, 0), s)
)

print(f"{'Scoreline':<12} {'Real WC %':>10}  {'Predicted %':>11}  {'Diff':>8}")
print('-' * 46)
for s in all_scores:
    real_pct = real_counts.get(s, 0) / real_total * 100
    pred_pct = pred_counts.get(s, 0) / pred_total * 100
    diff     = pred_pct - real_pct
    flag     = ' <--' if abs(diff) > 10 else ''
    if real_pct > 0 or pred_pct > 0:
        print(f"{s:<12} {real_pct:>9.1f}%  {pred_pct:>10.1f}%  {diff:>+7.1f}%{flag}")

print()
real_draw_pct = wc[wc['hi'] == wc['lo']].shape[0] / real_total * 100
pred_draw_pct = pred[pred['hi'] == pred['lo']].shape[0] / pred_total * 100
print(f"Draws:     Real WC {real_draw_pct:.1f}%   Predicted {pred_draw_pct:.1f}%")
print(f"Decisive:  Real WC {100-real_draw_pct:.1f}%   Predicted {100-pred_draw_pct:.1f}%")

print()
wc['total_goals'] = wc['home_score'] + wc['away_score']
pred['total_goals'] = pred['predicted_score_a'] + pred['predicted_score_b']
print(f"Avg goals/match:  Real WC {wc['total_goals'].mean():.2f}   Predicted {pred['total_goals'].mean():.2f}")

print()
print(f"Unique scorelines predicted: {pred['scoreline'].nunique()}")
print(f"Unique scorelines in real WC: {wc['scoreline'].nunique()}")
