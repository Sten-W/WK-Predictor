"""Simulate all 2026 World Cup group-stage matches and save predictions."""

import pandas as pd
import numpy as np
from itertools import combinations
from pathlib import Path
from data_loader import load_results, load_current_rankings, load_groups
from predict import predict_match

OUTPUTS_DIR  = Path(__file__).parent.parent / "outputs"
WINDOW       = 10
WINDOW_SHORT = 5
MIN_MATCHES  = 3


def _avg(history, key, window):
    recent = history[-window:]
    if len(recent) < MIN_MATCHES:
        return np.nan
    return float(np.mean([m[key] for m in recent]))


def _clean_sheet_rate(history, window=WINDOW):
    recent = history[-window:]
    if len(recent) < MIN_MATCHES:
        return np.nan
    return float(np.mean([1.0 if m["goals_conceded"] == 0 else 0.0 for m in recent]))


def _form(history, window=WINDOW):
    recent = history[-window:]
    if len(recent) < MIN_MATCHES:
        return np.nan
    return float(np.mean([m["points"] for m in recent])) / 3.0


def _h2h_goal_diff(h2h_list, window=5):
    recent = h2h_list[-window:]
    if not recent:
        return 0.0
    return float(np.mean(recent))


def compute_current_stats(results: pd.DataFrame, rankings: pd.DataFrame) -> pd.DataFrame:
    """
    Replay all competitive matches to get each team's most up-to-date stats.
    Also track head-to-head history for all team pairs.
    Returns a DataFrame indexed by team name, plus a h2h dict.
    """
    rankings_dict = dict(zip(rankings["country_full"], rankings["points"]))
    median_pts    = float(rankings["points"].median())

    history: dict[str, list] = {}
    h2h:     dict[tuple, list] = {}

    for _, match in results.sort_values("date").iterrows():
        home, away = match["home_team"], match["away_team"]
        gh, ga     = int(match["goals_home"]), int(match["goals_away"])
        pts_h = 3 if gh > ga else (1 if gh == ga else 0)
        pts_a = 3 - pts_h if gh != ga else 1

        for team, gs, gc, pts in [(home, gh, ga, pts_h), (away, ga, gh, pts_a)]:
            history.setdefault(team, []).append({
                "goals_scored": gs, "goals_conceded": gc, "points": pts,
            })

        h2h.setdefault((home, away), []).append(gh - ga)
        h2h.setdefault((away, home), []).append(ga - gh)

    rows = []
    for team, matches in history.items():
        rows.append({
            "team":             team,
            "attack_strength":  _avg(matches, "goals_scored",   WINDOW),
            "defense_strength": _avg(matches, "goals_conceded", WINDOW),
            "form":             _form(matches),
            "clean_sheet_rate": _clean_sheet_rate(matches),
            "recent_goals_5":   _avg(matches, "goals_scored",   WINDOW_SHORT),
            "ranking":          rankings_dict.get(team, median_pts),
        })

    df = pd.DataFrame(rows).set_index("team")
    for col in ["attack_strength", "defense_strength", "form", "clean_sheet_rate", "recent_goals_5"]:
        df[col] = df[col].fillna(df[col].median())

    return df, h2h


def simulate_group_stage():
    print("Loading data...")
    results  = load_results()
    rankings = load_current_rankings()
    groups   = load_groups()

    # Use competitive matches only for computing current form/attack/defence stats
    comp_results = results[results["is_competitive"] == 1].copy()

    print("Computing current team stats from competitive history...")
    stats, h2h = compute_current_stats(comp_results, rankings)

    all_predictions = []

    for group_name, group_df in groups.groupby("group"):
        teams = group_df["team"].tolist()
        print(f"\n--- Group {group_name} ---")

        for team_a, team_b in combinations(teams, 2):
            def get_stats(team, opponent):
                if team not in stats.index:
                    print(f"  WARNING: no history for {team}, using defaults")
                    base = stats.median().to_dict()
                else:
                    base = stats.loc[team].to_dict()
                base["h2h_goal_diff"] = _h2h_goal_diff(h2h.get((team, opponent), []))
                return base

            stats_a = get_stats(team_a, team_b)
            stats_b = get_stats(team_b, team_a)

            result = predict_match(team_a, team_b, stats_a, stats_b)
            result["group"] = group_name

            score = f"{result['predicted_score_a']}-{result['predicted_score_b']}"
            xg    = f"xG {result['expected_goals_a']:.2f}-{result['expected_goals_b']:.2f}"
            print(f"  {team_a:<30} vs {team_b:<30}  {score}  ({xg})")

            all_predictions.append(result)

    out_df = pd.DataFrame(all_predictions)[[
        "group", "team_a", "team_b",
        "expected_goals_a", "expected_goals_b",
        "predicted_score_a", "predicted_score_b",
    ]]
    out_path = OUTPUTS_DIR / "group_stage_predictions.csv"
    out_df.to_csv(out_path, index=False)
    print(f"\nAll {len(out_df)} predictions saved to {out_path}")


if __name__ == "__main__":
    simulate_group_stage()
