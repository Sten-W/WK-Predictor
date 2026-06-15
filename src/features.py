"""Build the training feature table from historical competitive match data."""

import pandas as pd
import numpy as np
from pathlib import Path
from data_loader import load_results, load_rankings_history, load_current_rankings, get_ranking_on_date

PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
WINDOW      = 10   # rolling window for attack / defence / form
WINDOW_SHORT = 5   # shorter window for recent goals
MIN_MATCHES  = 3   # minimum history before a row is included in training


def _avg(history: list, key: str, window: int) -> float:
    recent = history[-window:]
    if len(recent) < MIN_MATCHES:
        return np.nan
    return float(np.mean([m[key] for m in recent]))


def _clean_sheet_rate(history: list, window: int = WINDOW) -> float:
    """Fraction of last `window` matches where the team conceded 0 goals."""
    recent = history[-window:]
    if len(recent) < MIN_MATCHES:
        return np.nan
    return float(np.mean([1.0 if m["goals_conceded"] == 0 else 0.0 for m in recent]))


def _form(history: list, window: int = WINDOW) -> float:
    """Points per game (0–3) over last `window` matches, scaled to 0–1."""
    recent = history[-window:]
    if len(recent) < MIN_MATCHES:
        return np.nan
    return float(np.mean([m["points"] for m in recent])) / 3.0


def _h2h_goal_diff(h2h: list, window: int = 5) -> float:
    """Average goal difference (my goals − opponent goals) in last `window` h2h meetings."""
    recent = h2h[-window:]
    if len(recent) < 1:
        return 0.0           # neutral if no previous meetings
    return float(np.mean(recent))


def build_feature_table(results: pd.DataFrame, ranking_lookup: dict, fallback_lookup=None) -> pd.DataFrame:
    """
    Iterate through competitive matches chronologically.
    For each match produce two rows (one per team's attacking perspective).
    History and h2h dicts are updated AFTER features are read to avoid data leakage.
    """
    median_pts = 1200.0          # fallback ranking points for unknown teams
    history: dict[str, list] = {}
    h2h:     dict[tuple, list] = {}   # (team, opponent) → [goal_diff, ...]
    rows = []

    for _, match in results.sort_values("date").iterrows():
        home, away = match["home_team"], match["away_team"]
        gh, ga     = int(match["goals_home"]), int(match["goals_away"])
        date       = match["date"]

        hist_h = history.get(home, [])
        hist_a = history.get(away, [])
        h2h_ha = h2h.get((home, away), [])
        h2h_ah = h2h.get((away, home), [])

        # ── features (read before this match enters history) ────────────────
        att_h   = _avg(hist_h, "goals_scored",   WINDOW)
        def_h   = _avg(hist_h, "goals_conceded", WINDOW)
        att_a   = _avg(hist_a, "goals_scored",   WINDOW)
        def_a   = _avg(hist_a, "goals_conceded", WINDOW)

        form_h  = _form(hist_h)
        form_a  = _form(hist_a)

        csr_h   = _clean_sheet_rate(hist_h)
        csr_a   = _clean_sheet_rate(hist_a)

        rg5_h   = _avg(hist_h, "goals_scored", WINDOW_SHORT)
        rg5_a   = _avg(hist_a, "goals_scored", WINDOW_SHORT)

        h2h_h   = _h2h_goal_diff(h2h_ha)
        h2h_a   = _h2h_goal_diff(h2h_ah)

        pts_h   = get_ranking_on_date(home, date, ranking_lookup, fallback_lookup, median_pts)
        pts_a   = get_ranking_on_date(away, date, ranking_lookup, fallback_lookup, median_pts)

        is_comp = int(match["is_competitive"])
        base = {"date": date, "is_competitive": is_comp}

        rows.append({**base,
            "team": home, "opponent": away,
            "attack_strength":    att_h,
            "opponent_defense":   def_a,
            "form":               form_h,
            "clean_sheet_rate":   csr_h,
            "recent_goals_5":     rg5_h,
            "h2h_goal_diff":      h2h_h,
            "ranking_diff":       pts_h - pts_a,
            "opp_clean_sheet_rate": csr_a,   # defender's clean sheet rate
            "opp_form":             form_a,  # defender's form
            "goals_scored":       gh,
        })

        rows.append({**base,
            "team": away, "opponent": home,
            "attack_strength":    att_a,
            "opponent_defense":   def_h,
            "form":               form_a,
            "clean_sheet_rate":   csr_a,
            "recent_goals_5":     rg5_a,
            "h2h_goal_diff":      h2h_a,
            "ranking_diff":       pts_a - pts_h,
            "opp_clean_sheet_rate": csr_h,   # defender's clean sheet rate
            "opp_form":             form_h,  # defender's form
            "goals_scored":       ga,
        })

        # ── update history AFTER features are computed ───────────────────────
        pts_home = 3 if gh > ga else (1 if gh == ga else 0)
        pts_away = 3 - pts_home if gh != ga else 1

        for team, gs, gc, pts in [(home, gh, ga, pts_home), (away, ga, gh, pts_away)]:
            history.setdefault(team, []).append({
                "goals_scored": gs, "goals_conceded": gc, "points": pts,
            })

        h2h.setdefault((home, away), []).append(gh - ga)
        h2h.setdefault((away, home), []).append(ga - gh)

    return pd.DataFrame(rows)


def build_and_save() -> pd.DataFrame:
    print("Loading competitive match results...")
    results = load_results()
    print(f"  {len(results)} competitive matches loaded")

    print("Loading historical FIFA rankings...")
    _, ranking_lookup = load_rankings_history()
    current_df        = load_current_rankings()
    fallback_lookup   = dict(zip(current_df["country_full"], current_df["points"]))

    print("Building feature table...")
    df = build_feature_table(results, ranking_lookup, fallback_lookup)

    before = len(df)
    df = df.dropna(subset=["attack_strength", "opponent_defense", "form", "goals_scored"])
    print(f"  Dropped {before - len(df)} rows with insufficient history; {len(df)} rows remain")

    out = PROCESSED_DIR / "features.csv"
    df.to_csv(out, index=False)
    print(f"Saved to {out}")
    return df


if __name__ == "__main__":
    build_and_save()
