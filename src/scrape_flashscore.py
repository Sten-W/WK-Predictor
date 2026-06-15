"""
Flashscore odds scraper for WC 2026 group stage matches.

Phase 1: collect_match_urls()  — visits the fixtures page and records
         the Flashscore URL for every group-stage match.
         Output: data/raw/wc2026_match_urls.csv

Phase 2: scrape_odds()         — visits each match's odds-comparison page
         and records every bookmaker's 1X2 (full-time result) odds.
         Output: data/raw/wc2026_odds_raw.csv

Phase 3: calculate_summary()   — averages odds across bookmakers and
         converts to normalised implied win probabilities.
         Output: data/raw/wc2026_odds_summary.csv

Run: python src/scrape_flashscore.py
"""

import time
import random
import pandas as pd
from pathlib import Path
from datetime import datetime
from playwright.sync_api import sync_playwright, Page

RAW_DIR = Path(__file__).parent.parent / "data" / "raw"

FIXTURES_URL = "https://www.flashscore.com/football/world/world-championship/fixtures/"
URLS_CSV     = RAW_DIR / "wc2026_match_urls.csv"
ODDS_RAW_CSV = RAW_DIR / "wc2026_odds_raw.csv"
ODDS_SUM_CSV = RAW_DIR / "wc2026_odds_summary.csv"

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)

# NOTE ON SELECTORS
# Flashscore renders everything with JavaScript. The CSS class names below
# are based on Flashscore's current structure. If Phase 1 finds 0 matches
# or Phase 2 finds 0 bookmakers, open the page in your browser, right-click
# an element → Inspect, and update the relevant selector here.
#
#   Fixture page match rows  : [id^='g_1_']
#   Team name (home)         : .event__participant--home
#   Team name (away)         : .event__participant--away
#   Odds page table rows     : .ui-table__row
#   Bookmaker name cell      : a.prematchLink  (or the first <a> in the row)
#   Individual odds cells    : .oddsCell__odd


# ── helpers ───────────────────────────────────────────────────────────────────

def _dismiss_consent(page: Page) -> None:
    """Accept the GDPR cookie banner if it appears."""
    for selector in ["#onetrust-accept-btn-handler", "button.fc-cta-consent"]:
        try:
            page.locator(selector).click(timeout=4000)
            time.sleep(1.0)
            return
        except Exception:
            continue


def _delay(min_s: float = 2.5, max_s: float = 5.0) -> None:
    """Random pause so requests don't look like a machine."""
    time.sleep(random.uniform(min_s, max_s))


# ── Phase 1: collect match URLs ───────────────────────────────────────────────

def collect_match_urls() -> None:
    """
    Open the WC 2026 fixtures page and extract the match ID and team names
    for every listed fixture. Saves to wc2026_match_urls.csv.
    """
    print("=" * 60)
    print("Phase 1: collecting match URLs")
    print("=" * 60)
    now = datetime.utcnow().isoformat(timespec="seconds")

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=False)
        context = browser.new_context(user_agent=USER_AGENT)
        page    = context.new_page()

        print(f"  Opening: {FIXTURES_URL}")
        page.goto(FIXTURES_URL, wait_until="networkidle")
        time.sleep(3)
        _dismiss_consent(page)

        # Scroll twice to reveal any lazy-loaded match rows
        for _ in range(2):
            page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            time.sleep(2.0)

        # Extract all match data in a single JS call to avoid stale element handles.
        # Selectors confirmed from live page inspection 2026-06-01:
        #   Home/away containers : .event__homeParticipant / .event__awayParticipant
        #   Team name text       : [data-testid="wcl-scores-simple-text-01"]
        #   Match URL            : a.eventRowLink (href, strip ?mid= query param)
        raw = page.evaluate("""
            () => {
                const rows = document.querySelectorAll('[id^="g_1_"]');
                return Array.from(rows).map(row => {
                    const idAttr  = row.getAttribute('id');
                    const matchId = idAttr ? idAttr.split('_').pop() : null;

                    const linkEl  = row.querySelector('a.eventRowLink');
                    const href    = linkEl ? linkEl.getAttribute('href') : null;
                    const baseUrl = href   ? href.split('?')[0]         : null;

                    const homeDiv  = row.querySelector('.event__homeParticipant');
                    const awayDiv  = row.querySelector('.event__awayParticipant');
                    const homeSpan = homeDiv ? homeDiv.querySelector('[data-testid="wcl-scores-simple-text-01"]') : null;
                    const awaySpan = awayDiv ? awayDiv.querySelector('[data-testid="wcl-scores-simple-text-01"]') : null;

                    return {
                        match_id:  matchId,
                        team_home: homeSpan ? homeSpan.innerText.trim() : null,
                        team_away: awaySpan ? awaySpan.innerText.trim() : null,
                        match_url: baseUrl,
                    };
                });
            }
        """)
        print(f"  Found {len(raw)} match elements on the page")

        records = []
        for item in raw:
            match_id  = item.get("match_id")
            home      = item.get("team_home")
            away      = item.get("team_away")
            match_url = item.get("match_url")
            if not match_id or not home or not away or not match_url:
                continue

            # Ensure the base URL ends with a slash before appending the hash
            base      = match_url.rstrip("/") + "/"
            odds_url  = base + "#/odds-comparison/full-time-result/1x2"
            records.append({
                "match_id":       match_id,
                "team_home":      home,
                "team_away":      away,
                "flashscore_url": odds_url,
                "scraped_at":     now,
            })

        browser.close()

    df = pd.DataFrame(records)
    df.to_csv(URLS_CSV, index=False)
    print(f"\n  Saved {len(df)} URLs to {URLS_CSV}")

    if len(df) == 0:
        print("  ERROR: no matches found — check the selector [id^='g_1_'] in DevTools.")
    elif len(df) < 72:
        print(
            f"  WARNING: expected 72 group-stage matches but got {len(df)}. "
            "Odds for later rounds may not be listed yet."
        )
    else:
        print("  OK: 72 or more matches found.")


# ── Phase 2: scrape odds per match ────────────────────────────────────────────

def _scrape_one_match(page: Page, match_id: str, home: str, away: str, odds_url: str) -> list:
    """
    Navigate to a match's odds-comparison page and return one dict per
    bookmaker row with the three 1X2 decimal odds.
    odds_url is the full URL stored in wc2026_match_urls.csv.
    """
    url = odds_url
    now = datetime.utcnow().isoformat(timespec="seconds")

    # Use domcontentloaded — Flashscore's WebSocket connections prevent networkidle
    # from ever firing on match pages.
    page.goto(url, wait_until="domcontentloaded", timeout=60000)
    time.sleep(3)
    _dismiss_consent(page)

    # Wait specifically for an odds cell — this class only appears once the
    # hash-routing SPA has fully rendered the odds comparison tab.
    # (Other tables on the page like standings also use .ui-table__row,
    #  but only odds rows contain .oddsCell__odd.)
    try:
        page.wait_for_selector(".oddsCell__odd", timeout=25000)
    except Exception:
        snippet = page.evaluate("() => document.body.innerText.substring(0, 400)")
        print(f"    WARNING: no odds found for {home} vs {away}. Snippet: {snippet[:150]}")
        return []

    # Scroll to the bottom to trigger any lazy-loaded bookmaker rows
    page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
    time.sleep(1.5)

    # Extract all rows that contain odds cells in one JS call
    raw = page.evaluate("""
        () => {
            // Only pick rows that actually contain odds cells
            const rows = Array.from(document.querySelectorAll('.ui-table__row'))
                              .filter(r => r.querySelectorAll('.oddsCell__odd').length >= 3);
            return rows.map(row => {
                const cls      = row.getAttribute('class') || '';
                const nameEl   = row.querySelector('a.prematchLink, a');
                const oddsCels = row.querySelectorAll('.oddsCell__odd');
                return {
                    is_header: cls.includes('header'),
                    bookmaker: nameEl ? nameEl.innerText.trim() : null,
                    o_home:    oddsCels[0] ? oddsCels[0].innerText.trim() : null,
                    o_draw:    oddsCels[1] ? oddsCels[1].innerText.trim() : null,
                    o_away:    oddsCels[2] ? oddsCels[2].innerText.trim() : null,
                };
            });
        }
    """)

    records = []
    for item in raw:
        if item.get("is_header"):
            continue
        bookmaker = item.get("bookmaker") or ""
        if not bookmaker:
            continue
        try:
            o_home = float(item["o_home"])
            o_draw = float(item["o_draw"])
            o_away = float(item["o_away"])
        except (TypeError, ValueError):
            continue
        if o_home < 1.01 or o_draw < 1.01 or o_away < 1.01:
            continue
        records.append({
            "match_id":   match_id,
            "team_home":  home,
            "team_away":  away,
            "bookmaker":  bookmaker,
            "odds_home":  o_home,
            "odds_draw":  o_draw,
            "odds_away":  o_away,
            "scraped_at": now,
        })

    return records


def scrape_odds() -> None:
    """
    For every match in wc2026_match_urls.csv, scrape all listed bookmaker
    1X2 odds. Already-scraped matches are skipped so the script is resumable.
    """
    print("=" * 60)
    print("Phase 2: scraping odds from each match page")
    print("=" * 60)

    if not URLS_CSV.exists():
        print("  ERROR: wc2026_match_urls.csv not found — run Phase 1 first.")
        return

    urls_df  = pd.read_csv(URLS_CSV)
    done_ids = set()

    if ODDS_RAW_CSV.exists():
        done_ids = set(pd.read_csv(ODDS_RAW_CSV)["match_id"].unique())
        print(f"  {len(done_ids)} matches already scraped — skipping those")

    to_do = urls_df[~urls_df["match_id"].isin(done_ids)].reset_index(drop=True)
    print(f"  {len(to_do)} matches left to scrape\n")

    if to_do.empty:
        print("  Nothing to do.")
        return

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=False)
        context = browser.new_context(user_agent=USER_AGENT)
        page    = context.new_page()

        for i, row in to_do.iterrows():
            print(f"  [{i + 1}/{len(to_do)}] {row['team_home']} vs {row['team_away']}")

            records = _scrape_one_match(
                page, row["match_id"], row["team_home"], row["team_away"], row["flashscore_url"]
            )
            print(f"    ->{len(records)} bookmaker rows")

            if records:
                chunk        = pd.DataFrame(records)
                write_header = not ODDS_RAW_CSV.exists()
                chunk.to_csv(ODDS_RAW_CSV, mode="a", index=False, header=write_header)

            _delay(2.5, 5.0)

        browser.close()

    total = len(pd.read_csv(ODDS_RAW_CSV)) if ODDS_RAW_CSV.exists() else 0
    print(f"\n  Done. {total} total bookmaker rows saved to {ODDS_RAW_CSV}")


# ── Phase 3: averages and implied probabilities ───────────────────────────────

def calculate_summary() -> None:
    """
    Average the raw per-bookmaker odds per match, then normalise to
    implied win probabilities with the bookmaker overround removed.

    Normalisation:
        p_raw_X  = 1 / avg_odds_X
        p_norm_X = p_raw_X / (p_raw_home + p_raw_draw + p_raw_away)
    """
    print("=" * 60)
    print("Phase 3: calculating averages and implied probabilities")
    print("=" * 60)

    if not ODDS_RAW_CSV.exists():
        print("  ERROR: wc2026_odds_raw.csv not found — run Phase 2 first.")
        return

    df = pd.read_csv(ODDS_RAW_CSV)
    df = df[(df["odds_home"] >= 1.01) & (df["odds_draw"] >= 1.01) & (df["odds_away"] >= 1.01)]

    summary = []
    for match_id, grp in df.groupby("match_id"):
        home  = grp["team_home"].iloc[0]
        away  = grp["team_away"].iloc[0]

        avg_h = grp["odds_home"].mean()
        avg_d = grp["odds_draw"].mean()
        avg_a = grp["odds_away"].mean()

        p_h   = 1.0 / avg_h
        p_d   = 1.0 / avg_d
        p_a   = 1.0 / avg_a
        total = p_h + p_d + p_a

        summary.append({
            "match_id":          match_id,
            "team_home":         home,
            "team_away":         away,
            "avg_odds_home":     round(avg_h, 3),
            "avg_odds_draw":     round(avg_d, 3),
            "avg_odds_away":     round(avg_a, 3),
            "implied_prob_home": round(p_h / total, 4),
            "implied_prob_draw": round(p_d / total, 4),
            "implied_prob_away": round(p_a / total, 4),
            "bookmakers_count":  len(grp),
            "scraped_at":        grp["scraped_at"].iloc[0],
        })

    out = pd.DataFrame(summary)
    out.to_csv(ODDS_SUM_CSV, index=False)
    print(f"  Saved {len(out)} match summaries to {ODDS_SUM_CSV}\n")

    cols = [
        "team_home", "team_away",
        "implied_prob_home", "implied_prob_draw", "implied_prob_away",
        "bookmakers_count",
    ]
    print(out[cols].to_string(index=False))


# ── entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if URLS_CSV.exists():
        print("Phase 1: wc2026_match_urls.csv already exists — skipping.")
    else:
        collect_match_urls()
    scrape_odds()
    calculate_summary()
