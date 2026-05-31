import pandas as pd
import numpy as np
from pathlib import Path

RAW_DIR = Path(__file__).parent.parent / "data" / "raw"

COMPETITIVE_KEYWORDS = [
    "FIFA World Cup",
    "UEFA Euro",
    "Copa Am",
    "African Cup",
    "Africa Cup",
    "Asian Cup",
    "CONCACAF",
    "qualification",
    "Qualifier",
    "Nations League",
]

RANKINGS_NAME_MAP = {
    "Korea Republic":     "South Korea",
    "USA":                "United States",
    "IR Iran":            "Iran",
    "Congo DR":           "DR Congo",
    "Cabo Verde":         "Cape Verde",
    "Cape Verde Islands": "Cape Verde",
    "Curacao":            "Curaçao",
    "Côte d'Ivoire":      "Ivory Coast",
    "Türkiye":            "Turkey",
    "Czechia":            "Czech Republic",
}


def load_results() -> pd.DataFrame:
    """Load all match results from 2010 onwards with known scores (friendlies included)."""
    df = pd.read_csv(RAW_DIR / "match_results.csv", parse_dates=["date"], encoding="utf-8")
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    df = df[df["date"].dt.year >= 2010].copy()
    df = df.dropna(subset=["home_score", "away_score"])
    df["home_score"] = df["home_score"].astype(int)
    df["away_score"]  = df["away_score"].astype(int)
    df = df.rename(columns={"home_score": "goals_home", "away_score": "goals_away"})

    pattern = "|".join(COMPETITIVE_KEYWORDS)
    df["is_competitive"] = df["tournament"].str.contains(pattern, case=False, na=False).astype(int)

    return df.reset_index(drop=True)


def _build_ranking_lookup(hist: pd.DataFrame) -> dict:
    """
    Per-team lookup: team -> sorted list of (effective_date, points).
    Semester 1 → effective July 1 of that year.
    Semester 2 → effective January 1 of the following year.
    """
    lookup: dict[str, list] = {}
    for _, row in hist.iterrows():
        year, sem = int(row["date"]), int(row["semester"])
        eff_date  = pd.Timestamp(year, 7, 1) if sem == 1 else pd.Timestamp(year + 1, 1, 1)
        lookup.setdefault(row["team"], []).append((eff_date, float(row["total.points"])))
    for team in lookup:
        lookup[team].sort(key=lambda x: x[0])
    return lookup


def get_ranking_on_date(
    team: str,
    date: pd.Timestamp,
    hist_lookup: dict,
    fallback_lookup=None,
    default: float = 1200.0,
) -> float:
    """
    Return FIFA ranking points for a team on a given date.
    Priority:
      1. Most recent entry in the historical lookup that is <= date.
      2. If no historical entry exists, use the 2026 snapshot (fallback_lookup).
      3. If still not found, use the global median (default).
    """
    entries = hist_lookup.get(team)
    if entries:
        pts = None
        for eff_date, points in entries:
            if eff_date <= date:
                pts = points
            else:
                break
        if pts is not None:
            return pts

    if fallback_lookup and team in fallback_lookup:
        return fallback_lookup[team]

    return default


def load_rankings_history() -> tuple[pd.DataFrame, dict]:
    """Load historical rankings and return the raw df plus the date-indexed lookup."""
    df = pd.read_csv(RAW_DIR / "rankings_history.csv", encoding="utf-8")
    df["team"] = df["team"].replace(RANKINGS_NAME_MAP)
    lookup = _build_ranking_lookup(df)
    return df, lookup


def load_current_rankings() -> pd.DataFrame:
    """Load the 2026 snapshot rankings used for predicting the upcoming tournament."""
    df = pd.read_csv(RAW_DIR / "rankings_2026.csv", encoding="utf-8")
    df.columns = df.columns.str.strip().str.lower()
    df = df.rename(columns={"country": "country_full"})
    df["country_full"] = df["country_full"].replace(RANKINGS_NAME_MAP)
    return df[["country_full", "rank", "points"]].copy()


def load_groups() -> pd.DataFrame:
    return pd.read_csv(RAW_DIR / "groups_2026.csv", encoding="utf-8")
