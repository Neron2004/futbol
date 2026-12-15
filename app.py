from datetime import datetime, timedelta, timezone
import html
import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from scipy.stats import poisson
import streamlit as st

st.set_page_config(
    page_title="BULLET — Pronósticos Poisson",
    page_icon="⚽",
    layout="centered",
)

LOCAL_TZ = ZoneInfo("America/Tegucigalpa")

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0d1113;
        color: #f1f5f9;
    }
    header[data-testid="stHeader"] {
        background-color: #0d1113;
    }
    section[data-testid="stSidebar"] {
        background-color: #13181b;
        border-right: 1px solid #1f272b;
    }
    .bullet-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 8px 4px 14px 4px;
        border-bottom: 1px solid #1e2529;
        margin-bottom: 14px;
    }
    .bullet-title {
        font-size: 20px;
        font-weight: 800;
        letter-spacing: 1.5px;
        color: #ffffff;
    }
    .bullet-badge-sub {
        font-size: 11px;
        color: #94a3b8;
        background: #1a2125;
        padding: 4px 10px;
        border-radius: 999px;
        border: 1px solid #283238;
    }
    .league-header {
        display: flex;
        align-items: center;
        gap: 10px;
        margin: 18px 0 10px 4px;
        font-size: 13px;
        font-weight: 700;
        letter-spacing: 0.6px;
        color: #e2e8f0;
        text-transform: uppercase;
    }
    .league-flag {
        width: 22px;
        height: 22px;
        border-radius: 50%;
        object-fit: cover;
        background: #1e2529;
    }
    .match-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        background-color: #161c1f;
        border: 1px solid #222a2f;
        border-radius: 14px;
        padding: 14px 16px;
        margin-bottom: 10px;
    }
    .match-left {
        display: flex;
        align-items: center;
        gap: 12px;
        flex: 1;
        min-width: 0;
    }
    .match-time {
        font-size: 13px;
        font-weight: 600;
        color: #cbd5e1;
        min-width: 48px;
        text-align: center;
    }
    .match-time.live {
        color: #fb923c;
        font-weight: 800;
    }
    .teams-col {
        display: flex;
        flex-direction: column;
        gap: 8px;
        min-width: 0;
        flex: 1;
    }
    .team-line {
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 14px;
        font-weight: 600;
        color: #f8fafc;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .team-crest {
        width: 20px;
        height: 20px;
        object-fit: contain;
        flex-shrink: 0;
    }
    .match-right {
        display: flex;
        flex-direction: column;
        align-items: center;
        gap: 5px;
        margin-left: 10px;
    }
    .stars-row {
        font-size: 12px;
        letter-spacing: 1px;
        color: #facc15;
    }
    .stars-dim {
        color: #334155;
    }
    .pick-box {
        background: linear-gradient(180deg, #273618 0%, #1f2b14 100%);
        border: 1px solid #3f5724;
        border-radius: 10px;
        padding: 6px 12px;
        min-width: 104px;
        text-align: center;
    }
    .pick-market {
        font-size: 11px;
        font-weight: 800;
        color: #a3e635;
        text-transform: uppercase;
        letter-spacing: 0.4px;
    }
    .pick-odds {
        font-size: 15px;
        font-weight: 800;
        color: #ffffff;
        line-height: 1.2;
    }
    .pick-prob {
        font-size: 11px;
        font-weight: 600;
        color: #94a3b8;
    }
    .mini-stats {
        display: flex;
        gap: 8px;
        flex-wrap: wrap;
        margin-top: 6px;
        font-size: 11px;
        color: #94a3b8;
    }
    .mini-pill {
        background: #1c2428;
        border: 1px solid #29343a;
        border-radius: 8px;
        padding: 2px 7px;
    }
    div[data-testid="stButton"] > button[kind="secondary"] {
        background-color: #161c1f !important;
        color: #cbd5e1 !important;
        border: 1px solid #263036 !important;
        border-radius: 12px !important;
        font-weight: 700 !important;
        font-size: 12px !important;
    }
    div[data-testid="stButton"] > button[kind="primary"] {
        background-color: #a3e635 !important;
        color: #0d1113 !important;
        border: 1px solid #bef264 !important;
        border-radius: 12px !important;
        font-weight: 800 !important;
        font-size: 12px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

COMPETITIONS = {
    "PL": ("INGLATERRA • PREMIER LEAGUE", "https://crests.football-data.org/770.svg"),
    "PD": ("ESPAÑA • LALIGA", "https://crests.football-data.org/760.svg"),
    "BL1": ("ALEMANIA • BUNDESLIGA", "https://crests.football-data.org/759.svg"),
    "SA": ("ITALIA • SERIE A", "https://crests.football-data.org/784.svg"),
    "FL1": ("FRANCIA • LIGUE 1", "https://crests.football-data.org/773.svg"),
    "ELC": ("INGLATERRA • CHAMPIONSHIP", "https://crests.football-data.org/770.svg"),
    "DED": ("PAÍSES BAJOS • EREDIVISIE", "https://crests.football-data.org/8601.svg"),
    "PPL": ("PORTUGAL • PRIMEIRA LIGA", "https://crests.football-data.org/765.svg"),
    "BSA": ("BRASIL • BRASILEIRÃO SÉRIE A", "https://crests.football-data.org/764.svg"),
    "CDR": ("ESPAÑA • COPA DEL REY", "https://crests.football-data.org/760.svg"),
    "DFB": ("ALEMANIA • DFB-POKAL", "https://crests.football-data.org/759.svg"),
    "FAC": ("INGLATERRA • FA CUP", "https://crests.football-data.org/770.svg"),
    "CIT": ("ITALIA • COPPA ITALIA", "https://crests.football-data.org/784.svg"),
    "CDF": ("FRANCIA • COUPE DE FRANCE", "https://crests.football-data.org/773.svg"),
    "TDP": ("PORTUGAL • TAÇA DE PORTUGAL", "https://crests.football-data.org/765.svg"),
    "CL": ("EUROPA • CHAMPIONS LEAGUE", "https://crests.football-data.org/CL.png"),
    "CLI": ("SUDAMÉRICA • COPA LIBERTADORES", "https://crests.football-data.org/CLI.png"),
    "CS": ("SUDAMÉRICA • COPA SUDAMERICANA", "https://crests.football-data.org/CS.png"),
    "EC": ("EUROPA • EUROCOPA", "https://crests.football-data.org/EUR.svg"),
    "WC": ("INTERNACIONAL • COPA MUNDIAL", "https://crests.football-data.org/qatar.png"),
}

CUP_CODES = ["CDR", "DFB", "FAC", "CIT", "CDF", "TDP", "CL", "CLI", "CS"]
DEFAULT_LEAGUES = ["PL", "PD", "BL1", "SA", "FL1", "CL", "CDR", "DFB", "FAC"]
BASE_URL = "https://api.football-data.org/v4"


def get_default_token() -> str:
    try:
        return st.secrets.get("FOOTBALL_DATA_API_KEY", "")
    except Exception:
        return ""


def parse_local_dt(utc_str: str) -> datetime | None:
    if not utc_str:
        return None
    try:
        dt_utc = datetime.fromisoformat(utc_str.replace("Z", "+00:00"))
        if dt_utc.tzinfo is None:
            dt_utc = dt_utc.replace(tzinfo=timezone.utc)
        return dt_utc.astimezone(LOCAL_TZ)
    except ValueError:
        return None


@st.cache_data(ttl=1800)
def fetch_matches_window(token: str, date_from: str, date_to: str) -> list[dict]:
    headers = {"X-Auth-Token": token.strip()}
    url = f"{BASE_URL}/matches"
    params = {
        "dateFrom": date_from,
        "dateTo": date_to,
        "competitions": ",".join(COMPETITIONS.keys()),
    }
    resp = requests.get(url, headers=headers, params=params, timeout=15)
    if resp.status_code in (400, 403):
        fallback_codes = ["PL", "PD", "BL1", "SA", "FL1", "ELC", "DED", "PPL", "BSA", "CL", "EC", "WC"]
        params["competitions"] = ",".join(fallback_codes)
        resp = requests.get(url, headers=headers, params=params, timeout=15)
    if resp.status_code == 401:
        raise ValueError("Token inválido (HTTP 401).")
    if resp.status_code == 429:
        raise ValueError("Límite de 10 peticiones/minuto alcanzado. Espera 60 segundos.")
    resp.raise_for_status()
    return resp.json().get("matches", [])


@st.cache_data(ttl=3600)
def fetch_finished_by_comp(comp_code: str, token: str) -> pd.DataFrame:
    headers = {"X-Auth-Token": token.strip()}
    url = f"{BASE_URL}/competitions/{comp_code}/matches"
    resp = requests.get(url, headers=headers, params={"status": "FINISHED"}, timeout=15)
    if resp.status_code == 429:
        time.sleep(6)
        resp = requests.get(url, headers=headers, params={"status": "FINISHED"}, timeout=15)
    if resp.status_code != 200:
        return pd.DataFrame()
    rows = []
    for m in resp.json().get("matches", []):
        ft = m.get("score", {}).get("fullTime", {})
        hg, ag = ft.get("home"), ft.get("away")
        hn = m.get("homeTeam", {}).get("name")
        an = m.get("awayTeam", {}).get("name")
        if hg is not None and ag is not None and hn and an:
            rows.append(
                {
                    "home": hn,
                    "away": an,
                    "home_goals": int(hg),
                    "away_goals": int(ag),
                }
            )
    return pd.DataFrame(rows)


def weighted_mean(series: pd.Series, decay: float = 0.96) -> float:
    if series.empty:
        return 0.0
    n = len(series)
    weights = np.array([decay ** (n - 1 - i) for i in range(n)], dtype=float)
    weights /= weights.sum()
    return float(np.sum(series.to_numpy(dtype=float) * weights))


def analyze_match_poisson(
    df: pd.DataFrame,
    home_team: str,
    away_team: str,
    is_cup: bool = False,
    max_goals: int = 6,
) -> dict:
    if df.empty or len(df) < 5:
        lam_h, lam_a = (1.35, 1.10) if is_cup else (1.40, 1.15)
    else:
        avg_h = max(0.3, weighted_mean(df["home_goals"]))
        avg_a = max(0.3, weighted_mean(df["away_goals"]))

        hg = df[df["home"] == home_team]
        ag = df[df["away"] == away_team]

        prior_w = 3.5 if is_cup else 3.0
        raw_h_att = weighted_mean(hg["home_goals"]) / avg_h if not hg.empty else 1.0
        raw_h_def = weighted_mean(hg["away_goals"]) / avg_a if not hg.empty else 1.0
        raw_a_att = weighted_mean(ag["away_goals"]) / avg_a if not ag.empty else 1.0
        raw_a_def = weighted_mean(ag["home_goals"]) / avg_h if not ag.empty else 1.0

        h_att = (raw_h_att * len(hg) + 1.0 * prior_w) / (len(hg) + prior_w)
        h_def = (raw_h_def * len(hg) + 1.0 * prior_w) / (len(hg) + prior_w)
        a_att = (raw_a_att * len(ag) + 1.0 * prior_w) / (len(ag) + prior_w)
        a_def = (raw_a_def * len(ag) + 1.0 * prior_w) / (len(ag) + prior_w)

        lam_h = float(np.clip(h_att * a_def * avg_h, 0.25, 4.2))
        lam_a = float(np.clip(a_att * h_def * avg_a, 0.25, 4.2))

    r = np.arange(0, max_goals + 1)
    mat = np.outer(poisson.pmf(r, lam_h), poisson.pmf(r, lam_a))
    mat /= mat.sum()

    p_home = float(np.tril(mat, -1).sum())
    p_draw = float(np.trace(mat))
    p_away = float(np.triu(mat, 1).sum())

    tot_goals = np.add.outer(r, r)
    p_over_15 = float(mat[tot_goals > 1.5].sum())
    p_over_25 = float(mat[tot_goals > 2.5].sum())
    p_under_35 = float(mat[tot_goals < 3.5].sum())

    p_home_scores = float(1.0 - poisson.pmf(0, lam_h))
    p_away_scores = float(1.0 - poisson.pmf(0, lam_a))
    p_btts = p_home_scores * p_away_scores

    exp_total_goals = lam_h + lam_a
    closeness = 1.0 - min(abs(lam_h - lam_a) / 2.5, 1.0)
    cup_card_boost = 0.35 if is_cup else 0.0
    exp_corners = float(np.clip(7.6 + exp_total_goals * 0.95 + closeness * 1.1, 6.5, 13.5))
    exp_cards = float(
        np.clip(3.4 + closeness * 1.35 + (exp_total_goals - 2.2) * 0.25 + cup_card_boost, 2.5, 7.2)
    )

    markets = {
        "1X": p_home + p_draw,
        "X2": p_away + p_draw,
        "12": p_home + p_away,
        "MÁS 1.5": p_over_15,
        "MÁS 2.5": p_over_25,
        "MENOS 3.5": p_under_35,
        "BTTS SÍ": p_btts,
    }

    candidates = {k: v for k, v in markets.items() if 0.68 <= v <= 0.88}
    if candidates:
        best_mkt = max(candidates, key=candidates.get)
    else:
        best_mkt = min(markets, key=lambda k: abs(markets[k] - 0.76))

    prob = float(np.clip(markets[best_mkt], 0.50, 0.93))
    fair_odds = 1.0 / prob

    if prob >= 0.82:
        stars = 5
    elif prob >= 0.74:
        stars = 4
    elif prob >= 0.66:
        stars = 3
    else:
        stars = 2

    flat_idx = np.argsort(mat.ravel())[::-1][:3]
    top_scores = []
    for idx in flat_idx:
        gi, gj = divmod(int(idx), max_goals + 1)
        top_scores.append((f"{gi}-{gj}", float(mat[gi, gj]) * 100))

    return {
        "market": best_mkt,
        "odds": fair_odds,
        "prob": prob,
        "stars": stars,
        "lam_h": lam_h,
        "lam_a": lam_a,
        "exp_total_goals": exp_total_goals,
        "p_over_15": p_over_15,
        "p_over_25": p_over_25,
        "p_under_35": p_under_35,
        "p_btts": p_btts,
        "p_home_scores": p_home_scores,
        "p_away_scores": p_away_scores,
        "exp_corners": exp_corners,
        "exp_cards": exp_cards,
        "top_scores": top_scores,
        "matrix": mat,
    }


if "
