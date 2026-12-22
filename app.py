from datetime import datetime, timedelta, timezone
import html
import io
import json
import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from scipy.stats import poisson
import streamlit as st

st.set_page_config(
    page_title="BULLET.io — Análisis Deportivo & Poisson",
    page_icon="⚡",
    layout="wide",
)

LOCAL_TZ = ZoneInfo("America/Tegucigalpa")

st.markdown(
    """
    <style>
    .stApp {
        background-color: #060b14;
        color: #f1f5f9;
    }
    header[data-testid="stHeader"] {
        background-color: #060b14;
    }
    section[data-testid="stSidebar"] {
        background-color: #0b1220;
        border-right: 1px solid #1a273b;
    }
    .top-brand-bar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 10px 6px 14px 6px;
        border-bottom: 1px solid #162235;
        margin-bottom: 16px;
        gap: 12px;
        flex-wrap: wrap;
    }
    .brand-main {
        font-size: 28px;
        font-weight: 900;
        color: #16e088;
        letter-spacing: -0.5px;
        line-height: 1.05;
    }
    .brand-sub {
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.8px;
        color: #cbd5e1;
        text-transform: uppercase;
        margin-top: 3px;
    }
    .brand-formula {
        font-size: 12px;
        color: #94a3b8;
        margin-top: 3px;
    }
    .brand-formula span {
        color: #16e088;
        font-weight: 700;
    }
    .right-status-pill {
        background: #0d241c;
        border: 1px solid #195c43;
        color: #34d399;
        font-size: 12px;
        font-weight: 700;
        padding: 8px 14px;
        border-radius: 10px;
    }
    .panel-box {
        background: #0c1422;
        border: 1px solid #1b293e;
        border-radius: 14px;
        padding: 16px;
        margin-bottom: 12px;
    }
    .panel-title {
        font-size: 14px;
        font-weight: 800;
        color: #f8fafc;
        margin-bottom: 2px;
    }
    .panel-desc {
        font-size: 12px;
        color: #8496b0;
        margin-bottom: 10px;
    }
    .empty-stage {
        background: #0b1320;
        border: 1px solid #1a283d;
        border-radius: 14px;
        min-height: 240px;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        text-align: center;
        padding: 28px 18px;
        color: #94a3b8;
    }
    .empty-bolt {
        font-size: 32px;
        color: #475569;
        margin-bottom: 10px;
    }
    .radiography-box {
        background: #0f1b2d;
        border: 1px solid #1f3352;
        border-radius: 12px;
        padding: 14px 16px;
        margin: 10px 0 12px 0;
        font-size: 14px;
        line-height: 1.55;
        color: #e2e8f0;
    }
    .form-card {
        background: #0f1a2b;
        border: 1px solid #1d2f49;
        border-radius: 12px;
        padding: 12px 14px;
        margin-bottom: 12px;
    }
    .form-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 7px 0;
        gap: 10px;
    }
    .form-row + .form-row {
        border-top: 1px solid #192940;
    }
    .form-team {
        display: flex;
        align-items: center;
        gap: 8px;
        font-weight: 700;
        font-size: 14px;
    }
    .form-pills {
        display: flex;
        gap: 5px;
    }
    .fp-g { background: #16a34a; color: #fff; font-weight: 800; font-size: 11px; width: 22px; height: 22px; border-radius: 999px; display: inline-flex; align-items: center; justify-content: center; }
    .fp-e { background: #475569; color: #fff; font-weight: 800; font-size: 11px; width: 22px; height: 22px; border-radius: 999px; display: inline-flex; align-items: center; justify-content: center; }
    .fp-p { background: #e11d48; color: #fff; font-weight: 800; font-size: 11px; width: 22px; height: 22px; border-radius: 999px; display: inline-flex; align-items: center; justify-content: center; }
    .fp-n { background: #1e293b; color: #94a3b8; font-weight: 700; font-size: 10px; padding: 2px 7px; border-radius: 999px; }
    .prob-bar {
        display: flex;
        width: 100%;
        height: 36px;
        border-radius: 10px;
        overflow: hidden;
        gap: 3px;
        margin: 8px 0 12px 0;
    }
    .prob-seg {
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        font-size: 13px;
        color: #fff;
    }
    .val-card {
        background: #0f1a2b;
        border: 1px solid #1e314d;
        border-radius: 12px;
        padding: 12px 14px;
        position: relative;
        height: 100%;
    }
    .val-card.best-val {
        border-color: #16e088;
        background: #0d221c;
    }
    .best-tag {
        display: inline-block;
        background: #16e088;
        color: #05110b;
        font-size: 10px;
        font-weight: 900;
        padding: 2px 8px;
        border-radius: 999px;
        margin-bottom: 6px;
    }
    .val-line {
        display: flex;
        justify-content: space-between;
        font-size: 12px;
        color: #94a3b8;
        margin-top: 6px;
    }
    .val-line strong {
        color: #f8fafc;
        font-size: 13px;
    }
    .ev-pill-pos {
        background: #0f3827;
        border: 1px solid #16a34a;
        color: #4ade80;
        font-weight: 800;
        padding: 2px 8px;
        border-radius: 8px;
        font-size: 12px;
    }
    .ev-pill-neg {
        background: #331420;
        border: 1px solid #9f1239;
        color: #fda4af;
        font-weight: 800;
        padding: 2px 8px;
        border-radius: 8px;
        font-size: 12px;
    }
    .pick-fav-box {
        background: linear-gradient(90deg, #102542 0%, #0d1d33 100%);
        border: 1px solid #2563eb;
        border-radius: 14px;
        padding: 14px 18px;
        margin-top: 12px;
    }
    .pick-fav-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 10px;
        flex-wrap: wrap;
        margin-bottom: 10px;
    }
    .pick-fav-badge {
        background: #16a34a;
        color: #fff;
        font-size: 11px;
        font-weight: 900;
        padding: 4px 10px;
        border-radius: 8px;
    }
    .conf-badge {
        background: #1e3a8a;
        color: #bfdbfe;
        font-size: 11px;
        font-weight: 700;
        padding: 3px 9px;
        border-radius: 8px;
        margin-left: 6px;
    }
    .odds-chip {
        background: #0b1322;
        border: 1px solid #334155;
        color: #f8fafc;
        font-weight: 800;
        padding: 5px 12px;
        border-radius: 9px;
        font-size: 13px;
    }
    .featured-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin: 14px 0 10px 2px;
        font-size: 12px;
        font-weight: 800;
        letter-spacing: 0.7px;
        color: #cbd5e1;
        text-transform: uppercase;
    }
    .feat-card {
        background: #0d1626;
        border: 1px solid #1c2c44;
        border-radius: 14px;
        padding: 12px 14px;
        margin-bottom: 8px;
    }
    .feat-card.active {
        border-color: #16e088;
        background: #0f1d24;
    }
    .badges-row {
        display: flex;
        gap: 6px;
        flex-wrap: wrap;
        margin-bottom: 8px;
    }
    .badge-fav { background: #132c1e; border: 1px solid #22c55e; color: #4ade80; font-size: 10px; font-weight: 800; padding: 2px 8px; border-radius: 999px; }
    .badge-val { background: #12243a; border: 1px solid #38bdf8; color: #7dd3fc; font-size: 10px; font-weight: 800; padding: 2px 8px; border-radius: 999px; }
    .badge-bom { background: #27163b; border: 1px solid #a855f7; color: #d8b4fe; font-size: 10px; font-weight: 800; padding: 2px 8px; border-radius: 999px; }
    .feat-league { font-size: 10px; font-weight: 700; color: #7c8fa8; letter-spacing: 0.6px; text-transform: uppercase; margin-bottom: 6px; }
    .feat-team { display: flex; align-items: center; gap: 8px; font-size: 14px; font-weight: 700; color: #f8fafc; margin-bottom: 5px; }
    .feat-crest { width: 18px; height: 18px; object-fit: contain; }
    .feat-foot { display: flex; justify-content: space-between; align-items: center; font-size: 11px; color: #38bdf8; font-weight: 700; margin-top: 8px; padding-top: 6px; border-top: 1px solid #172438; }
    .alert-banner { background: #0d2219; border: 1px solid #166534; border-left: 4px solid #16e088; border-radius: 10px; padding: 9px 12px; margin-bottom: 8px; font-size: 12px; color: #dcfce7; }
    .res-win { color: #4ade80; font-weight: 800; margin-left: 4px; }
    .res-loss { color: #f87171; font-weight: 800; margin-left: 4px; }
    div[data-testid="stButton"] > button[kind="secondary"] {
        background-color: #0e1726 !important; color: #cbd5e1 !important; border: 1px solid #1e2e47 !important; border-radius: 10px !important; font-weight: 700 !important; font-size: 12px !important;
    }
    div[data-testid="stButton"] > button[kind="primary"] {
        background-color: #16e088 !important; color: #05110b !important; border: 1px solid #4ade80 !important; border-radius: 10px !important; font-weight: 800 !important; font-size: 12px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

FD_COMPETITIONS = {
    "PL": ("Premier League", "https://crests.football-data.org/770.svg"),
    "PD": ("LaLiga", "https://crests.football-data.org/760.svg"),
    "SD": ("LaLiga Hypermotion", "https://crests.football-data.org/760.svg"),
    "BL1": ("Bundesliga", "https://crests.football-data.org/759.svg"),
    "SA": ("Serie A", "https://crests.football-data.org/784.svg"),
    "FL1": ("Ligue 1", "https://crests.football-data.org/773.svg"),
    "ELC": ("Championship", "https://crests.football-data.org/770.svg"),
    "DED": ("Eredivisie", "https://crests.football-data.org/8601.svg"),
    "PPL": ("Primeira Liga", "https://crests.football-data.org/765.svg"),
    "BSA": ("Brasileirão Série A", "https://crests.football-data.org/764.svg"),
    "CL": ("Champions League", "https://crests.football-data.org/CL.png"),
    "EC": ("Eurocopa", "https://crests.football-data.org/EUR.svg"),
    "WC": ("Copa Mundial", "https://crests.football-data.org/qatar.png"),
}

CUP_META = {
    "UWCL": ("Champions League Fem.", "https://crests.football-data.org/CL.png", "PD", "5311", "uefa.w.champions_league", ["uefa.w.champions"], ""),
    "CDR": ("Copa del Rey", "https://crests.football-data.org/760.svg", "PD", "4483", "esp.copa_del_rey", [], ""),
    "FAC": ("FA Cup", "https://crests.football-data.org/770.svg", "PL", "4482", "eng.fa", [], ""),
    "EFL": ("Copa de la Liga Inglesa", "https://crests.football-data.org/770.svg", "PL", "4570", "eng.efl_cup", ["eng.league_cup"], ""),
    "DFB": ("DFB-Pokal", "https://crests.football-data.org/759.svg", "BL1", "4485", "ger.dfb_pokal", [], ""),
    "CIT": ("Coppa Italia", "https://crests.football-data.org/784.svg", "SA", "4502", "ita.coppa_italia", [], ""),
    "CDF": ("Coupe de France", "https://crests.football-data.org/773.svg", "FL1", "4484", "fra.coupe_de_france", [], ""),
    "KNVB": ("Copa Países Bajos", "https://crests.football-data.org/8601.svg", "DED", "4511", "ned.knvb_beker", ["ned.dutch_cup", "ned.knvb"], ""),
    "TACA": ("Taça de Portugal", "https://crests.football-data.org/765.svg", "PPL", "4512", "por.taca_de_portugal", ["por.cup"], ""),
}

OPENFOOTBALL_MULTI_URLS: dict[str, list[str]] = {
    "PL": [
        "https://raw.githubusercontent.com/openfootball/football.json/master/2026-27/en.1.json",
        "https://raw.githubusercontent.com/openfootball/football.json/master/2025-26/en.1.json",
        "https://raw.githubusercontent.com/openfootball/football.json/master/2024-25/en.1.json",
    ],
    "PD": [
        "https://raw.githubusercontent.com/openfootball/football.json/master/2026-27/es.1.json",
        "https://raw.githubusercontent.com/openfootball/football.json/master/2025-26/es.1.json",
        "https://raw.githubusercontent.com/openfootball/football.json/master/2024-25/es.1.json",
    ],
    "SD": [
        "https://raw.githubusercontent.com/openfootball/football.json/master/2026-27/es.2.json",
        "https://raw.githubusercontent.com/openfootball/football.json/master/2025-26/es.2.json",
    ],
    "BL1": [
        "https://raw.githubusercontent.com/openfootball/football.json/master/2026-27/de.1.json",
        "https://raw.githubusercontent.com/openfootball/football.json/master/2025-26/de.1.json",
        "https://raw.githubusercontent.com/openfootball/football.json/master/2024-25/de.1.json",
    ],
    "SA": [
        "https://raw.githubusercontent.com/openfootball/football.json/master/2026-27/it.1.json",
        "https://raw.githubusercontent.com/openfootball/football.json/master/2025-26/it.1.json",
        "https://raw.githubusercontent.com/openfootball/football.json/master/2024-25/it.1.json",
    ],
    "FL1": [
        "https://raw.githubusercontent.com/openfootball/football.json/master/2026-27/fr.1.json",
        "https://raw.githubusercontent.com/openfootball/football.json/master/2025-26/fr.1.json",
        "https://raw.githubusercontent.com/openfootball/football.json/master/2024-25/fr.1.json",
    ],
    "ELC": [
        "https://raw.githubusercontent.com/openfootball/football.json/master/2025-26/en.2.json",
        "https://raw.githubusercontent.com/openfootball/football.json/master/2024-25/en.2.json",
    ],
}

OPEN_MATCHDAY_RESULTS_URL = "https://raw.githubusercontent.com/oladeeayo/open-matchday/main/data/results_2627.csv"
OPEN_MATCHDAY_FIXTURES_URL = "https://raw.githubusercontent.com/oladeeayo/open-matchday/main/data/fixtures_2627.csv"

ALL_COMPETITIONS = {
    **FD_COMPETITIONS,
    **{k: (v[0], v[1]) for k, v in CUP_META.items()},
}

CUP_CODES = ["CL"] + list(CUP_META.keys())
DEFAULT_LEAGUES = ["PL", "PD", "SD", "BL1", "SA", "FL1", "CL"] + list(CUP_META.keys())

FD_BASE_URL = "https://api.football-data.org/v4"
ESPN_BASE_URL = "https://site.api.espn.com/apis/site/v2/sports/soccer"
THESPORTSDB_FREE_URL = "https://www.thesportsdb.com/api/v1/json/123"


def get_secret_or_default(key_name: str, default: str = "") -> str:
    try:
        return st.secrets.get(key_name, default) or default
    except Exception:
        return default


def parse_local_dt(utc_str: str) -> datetime | None:
    if not utc_str:
        return None
    try:
        dt_utc = datetime.fromisoformat(utc_str.replace("Z", "+00:00"))
        if dt_utc.tzinfo is None:
            dt_utc = dt_utc.replace(tzinfo=timezone.utc)
        return dt_utc.astimezone(LOCAL_TZ)
    except Exception:
        return None


def local_hm_to_utc_iso(date_iso: str, hm: str) -> str:
    try:
        dt_local = datetime.strptime(f"{date_iso} {hm}", "%Y-%m-%d %H:%M").replace(tzinfo=LOCAL_TZ)
        return dt_local.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:
        return f"{date_iso}T20:00:00Z"


def evaluate_market_hit(market_name: str, hg: int, ag: int) -> bool:
    total_g = hg + ag
    mkt = market_name.upper().strip()
    if mkt == "1":
        return hg > ag
    if mkt == "2":
        return ag > hg
    if mkt == "1X":
        return hg >= ag
    if mkt == "X2":
        return ag >= hg
    if mkt == "12":
        return hg != ag
    if mkt == "MÁS 1.5":
        return total_g > 1.5
    if mkt == "MÁS 2.5":
        return total_g > 2.5
    if mkt == "MENOS 3.5":
        return total_g < 3.5
    if mkt == "BTTS SÍ":
        return hg > 0 and ag > 0
    if mkt == "BTTS NO":
        return hg == 0 or ag == 0
    if "HÁNDICAP -0.5 LOCAL" in mkt:
        return hg > ag
    if "HÁNDICAP -0.5 VISITA" in mkt:
        return ag > hg
    if "HÁNDICAP -1 LOCAL" in mkt:
        return (hg - 1) > ag
    if "HÁNDICAP +1.5 VISITA" in mkt:
        return (ag + 1.5) > hg
    if "HÁNDICAP -1 VISITA" in mkt:
        return (ag - 1) > hg
    if "HÁNDICAP +1.5 LOCAL" in mkt:
        return (hg + 1.5) > ag
    if mkt.startswith("MARCADOR "):
        sc_part = mkt.replace("MARCADOR ", "").strip()
        if "-" in sc_part:
            p1, p2 = sc_part.split("-", 1)
            if p1.isdigit() and p2.isdigit():
                return hg == int(p1) and ag == int(p2)
    return False


def _infer_comp_code(league_raw: str, country_raw: str = "") -> str | None:
    lbl = f"{league_raw} {country_raw}".lower()
    if "premier league" in lbl and "women" not in lbl and ("england" in lbl or "premier" in lbl):
        return "PL"
    if "la liga" in lbl or "laliga" in lbl or "primera division" in lbl:
        if "hypermotion" in lbl or "segunda" in lbl or "2" in lbl:
            return "SD"
        return "PD"
    if "bundesliga" in lbl and "2" not in lbl:
        return "BL1"
    if "serie a" in lbl and ("italy" in lbl or "serie a" in lbl):
        return "SA"
    if "ligue 1" in lbl:
        return "FL1"
    if "championship" in lbl and "england" in lbl:
        return "ELC"
    if "eredivisie" in lbl:
        return "DED"
    if "primeira liga" in lbl or "liga portugal" in lbl:
        return "PPL"
    if "brasileirao" in lbl or "brasileirão" in lbl or ("serie a" in lbl and "brazil" in lbl):
        return "BSA"
    if "champions league" in lbl and ("women" in lbl or "uwcl" in lbl):
        return "UWCL"
    if "champions league" in lbl or "uefa champions" in lbl:
        return "CL"
    if "copa del rey" in lbl:
        return "CDR"
    if "fa cup" in lbl:
        return "FAC"
    if "efl" in lbl or "carabao" in lbl:
        return "EFL"
    if "dfb" in lbl or "pokal" in lbl:
        return "DFB"
    if "coppa italia" in lbl:
        return "CIT"
    if "coupe de france" in lbl:
        return "CDF"
    if "knvb" in lbl or "dutch cup" in lbl:
        return "KNVB"
    if "taca" in lbl or "taça" in lbl:
        return "TACA"
    return None


def _normalize_history_df(df_in: pd.DataFrame) -> pd.DataFrame:
    if df_in is None or df_in.empty:
        return pd.DataFrame(columns=["date", "home", "away", "home_goals", "away_goals", "comp_code"])

    col_map = {}
    for c in df_in.columns:
        cl = str(c).strip().lower()
        if cl in ("date", "fecha", "match_date"):
            col_map[c] = "date"
        elif cl in ("home", "local", "hometeam", "home_team", "team1"):
            col_map[c] = "home"
        elif cl in ("away", "visita", "visitante", "awayteam", "away_team", "team2"):
            col_map[c] = "away"
        elif cl in ("home_goals", "goles_local", "hg", "ft_home", "fthg"):
            col_map[c] = "home_goals"
        elif cl in ("away_goals", "goles_visita", "ag", "ft_away", "ftag"):
            col_map[c] = "away_goals"
        elif cl in ("league", "competition", "comp", "tournament"):
            col_map[c] = "league_raw"

    df_n = df_in.rename(columns=col_map)
    needed = {"home", "away", "home_goals", "away_goals"}
    if not needed.issubset(df_n.columns):
        return pd.DataFrame(columns=["date", "home", "away", "home_goals", "away_goals", "comp_code"])

    if "date" not in df_n.columns:
        df_n["date"] = ""
    if "league_raw" in df_n.columns:
        df_n["comp_code"] = df_n["league_raw"].apply(lambda x: _infer_comp_code(str(x or "")) or "")
    else:
        df_n["comp_code"] = ""

    df_n["home_goals"] = pd.to_numeric(df_n["home_goals"], errors="coerce")
    df_n["away_goals"] = pd.to_numeric(df_n["away_goals"], errors="coerce")
    df_n = df_n.dropna(subset=["home", "away", "home_goals", "away_goals"])
    df_n["home_goals"] = df_n["home_goals"].astype(int)
    df_n["away_goals"] = df_n["away_goals"].astype(int)
    return df_n[["date", "home", "away", "home_goals", "away_goals", "comp_code"]]


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_open_matchday_history() -> pd.DataFrame:
    try:
        r = requests.get(OPEN_MATCHDAY_RESULTS_URL, timeout=10)
        if r.status_code != 200:
            return pd.DataFrame(columns=["date", "home", "away", "home_goals", "away_goals", "comp_code"])
        df_raw = pd.read_csv(io.StringIO(r.text))
        return _normalize_history_df(df_raw)
    except Exception:
        return pd.DataFrame(columns=["date", "home", "away", "home_goals", "away_goals", "comp_code"])


@st.cache_data(ttl=300, show_spinner=False)
def fetch_open_matchday_fixtures(date_iso: str) -> list[dict]:
    out: list[dict] = []
    try:
        r = requests.get(OPEN_MATCHDAY_FIXTURES_URL, timeout=10)
        if r.status_code != 200:
            return out
        df_f = pd.read_csv(io.StringIO(r.text))
        if df_f.empty:
            return out
        for idx, row in df_f.iterrows():
            d_raw = str(row.get("date") or row.get("match_date") or "").strip()[:10]
            if d_raw != date_iso:
                continue
            h_n = str(row.get("home_team") or row.get("home") or "").strip()
            a_n = str(row.get("away_team") or row.get("away") or "").strip()
            if not h_n or not a_n:
                continue
            comp_code = _infer_comp_code(str(row.get("league") or row.get("competition") or ""), str(row.get("country") or ""))
            if not comp_code or comp_code not in ALL_COMPETITIONS:
                continue
            hm_raw = str(row.get("time") or row.get("kickoff") or "14:00").strip()[:5]
            if ":" not in hm_raw:
                hm_raw = "14:00"
            title, flag = ALL_COMPETITIONS[comp_code]
            hg_v = int(pd.to_numeric(row.get("home_goals"), errors="coerce") or 0)
            ag_v = int(pd.to_numeric(row.get("away_goals"), errors="coerce") or 0)
            st_raw = str(row.get("status") or "").upper()
            norm_st = "FINISHED" if any(k in st_raw for k in ("FT", "FINISHED", "FINAL")) else ("IN_PLAY" if any(k in st_raw for k in ("LIVE", "IN_PLAY")) else "TIMED")
            out.append({
                "id": f"omd_{idx}_{comp_code}_{date_iso}",
                "utcDate": local_hm_to_utc_iso(date_iso, hm_raw),
                "status": norm_st,
                "competition": {"code": comp_code, "name": title},
                "area": {"flag": flag},
                "homeTeam": {"name": h_n, "shortName": h_n, "crest": ""},
                "awayTeam": {"name": a_n, "shortName": a_n, "crest": ""},
                "score": {"fullTime": {"home": hg_v, "away": ag_v}},
            })
    except Exception:
        pass
    return out


def parse_uploaded_history(uploaded_file) -> pd.DataFrame:
    if uploaded_file is None:
        return pd.DataFrame(columns=["date", "home", "away", "home_goals", "away_goals", "comp_code"])
    try:
        raw_bytes = uploaded_file.getvalue()
        if (uploaded_file.name or "").lower().endswith(".json"):
            payload = json.loads(raw_bytes.decode("utf-8"))
            records = payload.get("matches", payload) if isinstance(payload, dict) else payload
            df_u = pd.DataFrame(records)
        else:
            df_u = pd.read_csv(io.BytesIO(raw_bytes))
        return _normalize_history_df(df_u)
    except Exception:
        return pd.DataFrame(columns=["date", "home", "away", "home_goals", "away_goals", "comp_code"])


def build_dated_cup_fixtures(date_iso: str, active_codes: list[str] | None = None) -> list[dict]:
    fixtures_by_date: dict[str, list[tuple[str, str, str, str, str, int, int]]] = {
        "2026-12-16": [
            ("KNVB", "GVVV Veenendaal", "Feyenoord", "11:45", "FINISHED", 0, 3),
            ("KNVB", "Hoek", "AZ Alkmaar", "13:00", "TIMED", 0, 0),
            ("KNVB", "PSV Eindhoven", "Vitesse", "14:00", "TIMED", 0, 0),
            ("UWCL", "Bayern München", "Barcelona", "14:00", "TIMED", 0, 0),
        ],
    }
    day_items = fixtures_by_date.get(date_iso, [])
    allowed = set(active_codes) if active_codes else None
    out: list[dict] = []
    for idx, (code, h_n, a_n, hm, st_val, hg_v, ag_v) in enumerate(day_items):
        if allowed is not None and code not in allowed:
            continue
        title, flag = ALL_COMPETITIONS.get(code, (code, ""))
        out.append({
            "id": f"cal_{idx}_{code}_{date_iso}",
            "utcDate": local_hm_to_utc_iso(date_iso, hm),
            "status": st_val,
            "competition": {"code": code, "name": title},
            "area": {"flag": flag},
            "homeTeam": {"name": h_n, "shortName": h_n, "crest": ""},
            "awayTeam": {"name": a_n, "shortName": a_n, "crest": ""},
            "score": {"fullTime": {"home": hg_v, "away": ag_v}},
        })
    return out


@st.cache_data(ttl=120, show_spinner=False)
def fetch_fd_matches(token: str, date_from: str, date_to: str) -> list[dict]:
    if not token or not token.strip():
        return []
    headers = {"X-Auth-Token": token.strip()}
    resp = requests.get(
        f"{FD_BASE_URL}/matches",
        headers=headers,
        params={"dateFrom": date_from, "dateTo": date_to, "competitions": ",".join(FD_COMPETITIONS.keys())},
        timeout=10,
    )
    if resp.status_code == 401:
        raise ValueError("Token de football-data.org inválido (HTTP 401).")
    if resp.status_code == 429:
        raise ValueError("Límite de 10 peticiones/minuto alcanzado. Espera 60 segundos.")
    resp.raise_for_status()
    return resp.json().get("matches", [])


@st.cache_data(ttl=120, show_spinner=False)
def fetch_thesportsdb_day_matches(date_iso: str) -> list[dict]:
    out: list[dict] = []
    try:
        r = requests.get(f"{THESPORTSDB_FREE_URL}/eventsday.php", params={"d": date_iso, "s": "Soccer"}, timeout=7)
        if r.status_code != 200:
            return out
        for ev in (r.json().get("events") or []):
            h_name = ev.get("strHomeTeam") or ""
            a_name = ev.get("strAwayTeam") or ""
            comp_code = _infer_comp_code(ev.get("strLeague") or "")
            if not h_name or not a_name or not comp_code:
                continue
            ev_date = ev.get("dateEvent") or date_iso
            ev_time = (ev.get("strTime") or "14:00:00")[:5]
            title, flag = ALL_COMPETITIONS.get(comp_code, (comp_code, ""))
            hg_raw, ag_raw = ev.get("intHomeScore"), ev.get("intAwayScore")
            has_score = str(hg_raw).isdigit() and str(ag_raw).isdigit()
            st_str = (ev.get("strStatus") or "").upper()
            norm_st = "FINISHED" if any(k in st_str for k in ("FT", "FINISHED", "AET", "PEN")) else ("IN_PLAY" if has_score and st_str not in ("", "NS", "NOT STARTED") else "TIMED")
            out.append({
                "id": f"tsdb_{ev.get('idEvent', f'{h_name}_{a_name}')}",
                "utcDate": local_hm_to_utc_iso(ev_date, ev_time),
                "status": norm_st,
                "competition": {"code": comp_code, "name": title},
                "area": {"flag": flag},
                "homeTeam": {"name": h_name, "shortName": h_name, "crest": ev.get("strHomeTeamBadge") or ""},
                "awayTeam": {"name": a_name, "shortName": a_name, "crest": ev.get("strAwayTeamBadge") or ""},
                "score": {"fullTime": {"home": int(hg_raw) if has_score else 0, "away": int(ag_raw) if has_score else 0}},
            })
    except Exception:
        pass
    return out


@st.cache_data(ttl=120, show_spinner=False)
def fetch_free_extra_matches(comp_codes: tuple[str, ...], date_list: tuple[str, ...]) -> list[dict]:
    espn_map: dict[str, tuple[list[str], str, str]] = {
        "PL": (["eng.1"], ALL_COMPETITIONS["PL"][0], ALL_COMPETITIONS["PL"][1]),
        "PD": (["esp.1"], ALL_COMPETITIONS["PD"][0], ALL_COMPETITIONS["PD"][1]),
        "SD": (["esp.2"], ALL_COMPETITIONS["SD"][0], ALL_COMPETITIONS["SD"][1]),
        "BL1": (["ger.1"], ALL_COMPETITIONS["BL1"][0], ALL_COMPETITIONS["BL1"][1]),
        "SA": (["ita.1"], ALL_COMPETITIONS["SA"][0], ALL_COMPETITIONS["SA"][1]),
        "FL1": (["fra.1"], ALL_COMPETITIONS["FL1"][0], ALL_COMPETITIONS["FL1"][1]),
        "CL": (["uefa.champions"], ALL_COMPETITIONS["CL"][0], ALL_COMPETITIONS["CL"][1]),
    }
    for c_code, c_meta in CUP_META.items():
        espn_map[c_code] = ([c_meta[4]] + list(c_meta[5]), c_meta[0], c_meta[1])

    found: list[dict] = []
    seen: set[str] = set()
    expanded_dates = list(date_list)
    for d_str in date_list:
        try:
            d_next = (datetime.fromisoformat(d_str).date() + timedelta(days=1)).isoformat()
            if d_next not in expanded_dates:
                expanded_dates.append(d_next)
        except Exception:
            pass
    compact_dates = [d.replace("-", "") for d in expanded_dates]

    for code in comp_codes:
        if code not in espn_map:
            continue
        slugs, title, flag = espn_map[code]
        for slug in slugs:
            for c_date in compact_dates:
                try:
                    r = requests.get(f"{ESPN_BASE_URL}/{slug}/scoreboard", params={"dates": c_date}, timeout=6)
                    if r.status_code != 200:
                        continue
                    for ev in r.json().get("events", []):
                        comps = ev.get("competitions", [])
                        if not comps:
                            continue
                        competitors = comps[0].get("competitors", [])
                        home_c = next((c for c in competitors if c.get("homeAway") == "home"), None)
                        away_c = next((c for c in competitors if c.get("homeAway") == "away"), None)
                        if not home_c or not away_c:
                            continue
                        h_name = home_c.get("team", {}).get("shortDisplayName") or home_c.get("team", {}).get("displayName", "Local")
                        a_name = away_c.get("team", {}).get("shortDisplayName") or away_c.get("team", {}).get("displayName", "Visita")
                        utc_dt = ev.get("date", "")
                        local_dt = parse_local_dt(utc_dt)
                        key = f"{code}_{h_name.lower()}_{a_name.lower()}_{local_dt.strftime('%Y-%m-%d') if local_dt else utc_dt[:10]}"
                        if key in seen:
                            continue
                        seen.add(key)
                        st_name = (comps[0].get("status", {}).get("type", {}).get("name") or "").upper()
                        if any(k in st_name for k in ("POSTPONED", "CANCELLED", "CANCELED")):
                            continue
                        norm_st = "FINISHED" if any(k in st_name for k in ("FINAL", "FULL")) else ("IN_PLAY" if any(k in st_name for k in ("IN_PROGRESS", "HALFTIME")) else "TIMED")
                        found.append({
                            "id": f"espn_{ev.get('id', key)}",
                            "utcDate": utc_dt,
                            "status": norm_st,
                            "competition": {"code": code, "name": title},
                            "area": {"flag": flag},
                            "homeTeam": {"name": h_name, "shortName": h_name, "crest": home_c.get("team", {}).get("logo", "")},
                            "awayTeam": {"name": a_name, "shortName": a_name, "crest": away_c.get("team", {}).get("logo", "")},
                            "score": {"fullTime": {"home": int(home_c.get("score") or 0) if str(home_c.get("score", "")).isdigit() else 0, "away": int(away_c.get("score") or 0) if str(away_c.get("score", "")).isdigit() else 0}},
                        })
                except Exception:
                    pass
    return found


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_finished_by_comp_with_meta(comp_code: str, token: str) -> tuple[pd.DataFrame, list[str]]:
    target_code = CUP_META[comp_code][2] if comp_code in CUP_META else comp_code
    rows: list[dict] = []
    sources_used: list[str] = []

    if target_code in FD_COMPETITIONS and token and token.strip():
        try:
            headers = {"X-Auth-Token": token.strip()}
            resp = requests.get(f"{FD_BASE_URL}/competitions/{target_code}/matches", headers=headers, params={"status": "FINISHED"}, timeout=10)
            if resp.status_code == 429:
                time.sleep(2)
                resp = requests.get(f"{FD_BASE_URL}/competitions/{target_code}/matches", headers=headers, params={"status": "FINISHED"}, timeout=10)
            if resp.status_code == 200:
                fd_count = 0
                for m in resp.json().get("matches", []):
                    ft = m.get("score", {}).get("fullTime", {})
                    hg, ag = ft.get("home"), ft.get("away")
                    hn, an = m.get("homeTeam", {}).get("name"), m.get("awayTeam", {}).get("name")
                    if hg is not None and ag is not None and hn and an:
                        rows.append({"date": (m.get("utcDate") or "")[:10], "home": hn, "away": an, "home_goals": int(hg), "away_goals": int(ag), "comp_code": target_code})
                        fd_count += 1
                if fd_count > 0:
                    sources_used.append(f"football-data.org ({fd_count})")
        except Exception:
            pass

    for of_url in OPENFOOTBALL_MULTI_URLS.get(target_code, []):
        try:
            r_of = requests.get(of_url, timeout=8)
            if r_of.status_code == 200:
                of_count = 0
                for m in r_of.json().get("matches", []):
                    ft = m.get("score", {}).get("ft") if isinstance(m.get("score"), dict) else None
                    hn, an = m.get("team1"), m.get("team2")
                    if ft and len(ft) == 2 and hn and an:
                        rows.append({"date": m.get("date") or "", "home": hn, "away": an, "home_goals": int(ft[0]), "away_goals": int(ft[1]), "comp_code": target_code})
                        of_count += 1
                if of_count > 0:
                    sources_used.append(f"openfootball {of_url.split('/')[-2]} ({of_count})")
        except Exception:
            pass

    df_omd = fetch_open_matchday_history()
    if not df_omd.empty:
        omd_sub = df_omd[df_omd["comp_code"] == target_code]
        if not omd_sub.empty:
            for _, r_o in omd_sub.iterrows():
                rows.append({"date": str(r_o.get("date") or ""), "home": str(r_o["home"]), "away": str(r_o["away"]), "home_goals": int(r_o["home_goals"]), "away_goals": int(r_o["away_goals"]), "comp_code": target_code})
            sources_used.append(f"open-matchday 26/27 ({len(omd_sub)})")

    if not sources_used:
        sources_used.append("Sin historial cargado (promedio neutral)")
    return pd.DataFrame(rows), sources_used


def normalize_team_tokens(name: str) -> set[str]:
    stop_words = {"fc", "cf", "fk", "sc", "cd", "ud", "ac", "as", "afc", "ssc", "vfb", "sv", "rb", "rc", "sd", "ca", "club", "futbol", "fútbol", "football", "deportivo", "real", "atletico", "atlético", "women", "w", "fem", "femenino", "the", "de", "del", "la", "las", "los", "united", "city"}
    cleaned = name.lower().replace("ä", "a").replace("ö", "o").replace("ü", "u").replace("é", "e").replace("á", "a").replace("í", "i").replace("ó", "o").replace("ú", "u").replace("ø", "o").replace("å", "a").replace("æ", "ae")
    for ch in ["-", "/", ".", ",", "'", "’", "(", ")"]:
        cleaned = cleaned.replace(ch, " ")
    tokens = {w.strip() for w in cleaned.split() if len(w.strip()) >= 3 and w.strip() not in stop_words}
    return tokens or ({cleaned.strip()} if len(cleaned.strip()) >= 3 else set())


def teams_match_loosely(target_name: str, candidate_name: str) -> bool:
    t_low, c_low = target_name.lower().strip(), candidate_name.lower().strip()
    if not t_low or not c_low:
        return False
    if t_low == c_low or t_low in c_low or c_low in t_low:
        return True
    t_toks, c_toks = normalize_team_tokens(target_name), normalize_team_tokens(candidate_name)
    if t_toks & c_toks:
        return True
    return any(len(a) >= 4 and len(b) >= 4 and (a in b or b in a) for a in t_toks for b in c_toks)


def enrich_matches_with_live_scores(base_matches: list[dict], score_sources: list[dict]) -> list[dict]:
    live_candidates = [sm for sm in score_sources if str(sm.get("status") or "").upper() in ("FINISHED", "IN_PLAY", "PAUSED", "FT", "FINAL")]
    enriched = []
    for m in base_matches:
        m_copy = {**m, "homeTeam": dict(m.get("homeTeam", {})), "awayTeam": dict(m.get("awayTeam", {})), "score": {"fullTime": dict(m.get("score", {}).get("fullTime", {}))}}
        m_hg = int(m_copy["score"]["fullTime"].get("home") or 0)
        m_ag = int(m_copy["score"]["fullTime"].get("away") or 0)
        if str(m_copy.get("status") or "").upper() == "FINISHED" and (m_hg + m_ag > 0):
            enriched.append(m_copy)
            continue
        h_n = m_copy["homeTeam"].get("name") or m_copy["homeTeam"].get("shortName") or ""
        a_n = m_copy["awayTeam"].get("name") or m_copy["awayTeam"].get("shortName") or ""
        m_dt = parse_local_dt(m_copy.get("utcDate", ""))
        m_day = m_dt.strftime("%Y-%m-%d") if m_dt else ""
        for cand in live_candidates:
            c_dt = parse_local_dt(cand.get("utcDate", ""))
            c_day = c_dt.strftime("%Y-%m-%d") if c_dt else ""
            if m_day and c_day and m_day != c_day:
                continue
            ch_n = cand.get("homeTeam", {}).get("name") or cand.get("homeTeam", {}).get("shortName") or ""
            ca_n = cand.get("awayTeam", {}).get("name") or cand.get("awayTeam", {}).get("shortName") or ""
            if teams_match_loosely(h_n, ch_n) and teams_match_loosely(a_n, ca_n):
                c_hg = int(cand.get("score", {}).get("fullTime", {}).get("home") or 0)
                c_ag = int(cand.get("score", {}).get("fullTime", {}).get("away") or 0)
                c_st = str(cand.get("status") or "").upper()
                if c_st in ("FINISHED", "FT", "FINAL") or (c_hg + c_ag) > 0:
                    m_copy["status"] = "FINISHED" if c_st in ("FINISHED", "FT", "FINAL") else c_st
                    m_copy["score"]["fullTime"] = {"home": c_hg, "away": c_ag}
                if not m_copy["homeTeam"].get("crest") and cand.get("homeTeam", {}).get("crest"):
                    m_copy["homeTeam"]["crest"] = cand["homeTeam"]["crest"]
                if not m_copy["awayTeam"].get("crest") and cand.get("awayTeam", {}).get("crest"):
                    m_copy["awayTeam"]["crest"] = cand["awayTeam"]["crest"]
                break
        enriched.append(m_copy)
    return enriched


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_h2h_last_5(home_team: str, away_team: str, df_comp: pd.DataFrame, df_custom: pd.DataFrame) -> list[dict]:
    h2h_items: list[dict] = []
    seen_keys: set[str] = set()
    df_omd = fetch_open_matchday_history()

    def same_pair(a: str, b: str) -> bool:
        return (teams_match_loosely(home_team, a) and teams_match_loosely(away_team, b)) or (teams_match_loosely(home_team, b) and teams_match_loosely(away_team, a))

    for src_df in [df_custom, df_omd, df_comp]:
        if src_df is not None and not src_df.empty and {"home", "away", "home_goals", "away_goals"}.issubset(src_df.columns):
            for _, row in src_df.iterrows():
                eh, ea = str(row["home"]), str(row["away"])
                if same_pair(eh, ea):
                    key = f"{row.get('date', '')}_{eh.lower()}_{ea.lower()}_{row['home_goals']}_{row['away_goals']}"
                    if key not in seen_keys:
                        seen_keys.add(key)
                        h2h_items.append({"date": str(row.get("date") or ""), "home": eh, "away": ea, "home_goals": int(row["home_goals"]), "away_goals": int(row["away_goals"])})

    h2h_items.sort(key=lambda x: x.get("date") or "", reverse=True)
    return h2h_items[:5]


def weighted_mean(series: pd.Series, decay: float = 0.96) -> float:
    if series.empty:
        return 0.0
    n = len(series)
    weights = np.array([decay ** (n - 1 - i) for i in range(n)], dtype=float)
    weights /= weights.sum()
    return float(np.sum(series.to_numpy(dtype=float) * weights))


def match_team_rows(df: pd.DataFrame, col: str, team_name: str) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["date", "home", "away", "home_goals", "away_goals"])
    exact = df[df[col] == team_name]
    if not exact.empty:
        return exact
    token_word = team_name.lower().replace("fc", "").replace("cf", "").replace("fem.", "").strip()
    return df[df[col].str.lower().str.contains(token_word, regex=False, na=False)] if len(token_word) >= 4 else exact


def compute_team_form_and_rest(df: pd.DataFrame, team_name: str, match_date_iso: str) -> tuple[list[str], str]:
    if df is None or df.empty:
        return [], "N/D"
    sub = df[df["home"].apply(lambda x: teams_match_loosely(team_name, str(x))) | df["away"].apply(lambda x: teams_match_loosely(team_name, str(x)))].copy()
    if sub.empty:
        return [], "N/D"
    if "date" in sub.columns and sub["date"].astype(str).str.len().ge(8).any():
        sub = sub.sort_values("date")
    letters: list[str] = []
    for _, row in sub.tail(5).iterrows():
        is_h = teams_match_loosely(team_name, str(row["home"]))
        gf = int(row["home_goals"]) if is_h else int(row["away_goals"])
        ga = int(row["away_goals"]) if is_h else int(row["home_goals"])
        letters.append("G" if gf > ga else ("E" if gf == ga else "P"))
    rest_txt = "N/D"
    if "date" in sub.columns:
        valid_dates = [str(d)[:10] for d in sub["date"].tolist() if len(str(d)[:10]) == 10 and str(d)[:10] < match_date_iso]
        if valid_dates:
            try:
                diff_days = max(0, (datetime.fromisoformat(match_date_iso).date() - datetime.fromisoformat(max(valid_dates)).date()).days)
                rest_txt = f"{diff_days}d"
            except Exception:
                pass
    return letters, rest_txt


def render_form_pills_html(letters: list[str]) -> str:
    if not letters:
        return '<span class="fp-n">Sin historial</span>'
    parts = []
    for ch in letters:
        cls = "fp-g" if ch == "G" else ("fp-e" if ch == "E" else "fp-p")
        parts.append(f'<span class="{cls}">{ch}</span>')
    return f'<div class="form-pills">{"".join(parts)}</div>'


def build_radiography(home_team: str, away_team: str, h_form: list[str], a_form: list[str], lam_h: float, lam_a: float, exp_total: float) -> str:
    h_wins = h_form.count("G")
    a_losses = a_form.count("P")
    fav = home_team if lam_h >= lam_a else away_team
    dog = away_team if lam_h >= lam_a else home_team
    fav_txt = (
        f"El {fav}, con {h_wins}/5 triunfos recientes y potencia ofensiva (λ {max(lam_h, lam_a):.2f})"
        if fav == home_team
        else f"El {fav} muestra mayor empuje visitante (λ {lam_a:.2f})"
    )
    dog_txt = (
        f"un {dog} con {a_losses}/5 derrotas recientes y margen defensivo ajustado"
        if a_losses >= 2
        else f"un {dog} que buscará sostener el bloque"
    )
    ritmo = "ritmo abierto con tendencia a goles" if exp_total >= 2.60 else ("duelo contenido de marcador corto" if exp_total < 2.15 else "encuentro de ritmo equilibrado")
    return f"Radiografía del Partido: {fav_txt}, se enfrenta a {dog_txt}. Se espera un {ritmo} (xG estimado {exp_total:.2f})."


def build_odds_comparison(market_name: str, prob: float, conservative_odds: float) -> list[dict]:
    fair_odds = 1.0 / max(prob, 0.05)
    rows = []
    for book, od in [
        ("BULLET Ref.", conservative_odds),
        ("Pinnacle Ref.", round(max(1.08, fair_odds * 0.985), 2)),
        ("1xBet Ref.", round(max(1.08, fair_odds * 0.95), 2)),
        ("Bet365 Ref.", round(max(1.08, fair_odds * 0.93), 2)),
    ]:
        ev_val = (prob * od) - 1.0
        rows.append({"Casa / Ref.": book, "Mercado": market_name, "Cuota": f"@{od:.2f}", "EV": f"{ev_val*100:+.1f}%", "Value": "🔥 SÍ" if ev_val >= 0.03 else "No"})
    return rows


def analyze_match_poisson(
    df: pd.DataFrame,
    h2h_list: list[dict],
    home_team: str,
    away_team: str,
    is_cup: bool = False,
    risk_profile: str = "Conservador (@1.15+)",
    is_live: bool = False,
    live_hg: int = 0,
    live_ag: int = 0,
    live_min: int = 45,
    injury_home_penalty: float = 0.0,
    injury_away_penalty: float = 0.0,
    weather_impact: str = "Normal",
    max_goals: int = 6,
) -> dict:
    has_real_hist = (not df.empty) and (len(df) >= 5)
    hg_count = ag_count = 0

    if not has_real_hist:
        lam_h, lam_a = (1.15, 1.15) if is_cup else (1.25, 1.05)
    else:
        avg_h = float(np.clip(weighted_mean(df["home_goals"]), 0.70, 1.90))
        avg_a = float(np.clip(weighted_mean(df["away_goals"]), 0.60, 1.70))
        hg, ag = match_team_rows(df, "home", home_team), match_team_rows(df, "away", away_team)
        hg_count, ag_count = len(hg), len(ag)
        prior_w = 3.0 if is_cup else 2.5
        h_att = (float(np.clip(weighted_mean(hg["home_goals"]) / avg_h, 0.55, 1.70)) * len(hg) + prior_w) / (len(hg) + prior_w) if not hg.empty else 1.0
        h_def = (float(np.clip(weighted_mean(hg["away_goals"]) / avg_a, 0.55, 1.60)) * len(hg) + prior_w) / (len(hg) + prior_w) if not hg.empty else 1.0
        a_att = (float(np.clip(weighted_mean(ag["away_goals"]) / avg_a, 0.55, 1.70)) * len(ag) + prior_w) / (len(ag) + prior_w) if not ag.empty else 1.0
        a_def = (float(np.clip(weighted_mean(ag["home_goals"]) / avg_h, 0.55, 1.60)) * len(ag) + prior_w) / (len(ag) + prior_w) if not ag.empty else 1.0
        lam_h = float(np.clip(h_att * a_def * avg_h, 0.35, 3.20))
        lam_a = float(np.clip(a_att * h_def * avg_a, 0.25, 2.80))

    if len(h2h_list) >= 3:
        h_pts = [int(it["home_goals"]) if teams_match_loosely(home_team, it["home"]) else int(it["away_goals"]) for it in h2h_list]
        a_pts = [int(it["away_goals"]) if teams_match_loosely(home_team, it["home"]) else int(it["home_goals"]) for it in h2h_list]
        lam_h = float(np.clip(0.85 * lam_h + 0.15 * float(np.mean(h_pts)), 0.35, 3.20))
        lam_a = float(np.clip(0.85 * lam_a + 0.15 * float(np.mean(a_pts)), 0.25, 2.80))

    if injury_home_penalty > 0:
        lam_h = float(np.clip(lam_h * (1.0 - injury_home_penalty), 0.25, 3.20))
    if injury_away_penalty > 0:
        lam_a = float(np.clip(lam_a * (1.0 - injury_away_penalty), 0.25, 2.80))
    if weather_impact == "Lluvia fuerte / Viento":
        lam_h, lam_a = float(np.clip(lam_h * 0.88, 0.25, 3.20)), float(np.clip(lam_a * 0.88, 0.25, 2.80))
    elif weather_impact == "Calor intenso":
        lam_h, lam_a = float(np.clip(lam_h * 0.94, 0.25, 3.20)), float(np.clip(lam_a * 0.94, 0.25, 2.80))

    r = np.arange(0, max_goals + 1)
    if is_live:
        rem_frac = float(np.clip((90.0 - float(live_min)) / 90.0, 0.03, 1.0))
        rem_h, rem_a = max(0.05, lam_h * rem_frac), max(0.05, lam_a * rem_frac)
        mat = np.zeros((max_goals + 1, max_goals + 1), dtype=float)
        for i in range(live_hg, max_goals + 1):
            for j in range(live_ag, max_goals + 1):
                mat[i, j] = float(poisson.pmf(i - live_hg, rem_h) * poisson.pmf(j - live_ag, rem_a))
        mat = mat / mat.sum() if mat.sum() > 0 else mat
        exp_total_goals = float(live_hg + live_ag + rem_h + rem_a)
    else:
        mat = np.outer(poisson.pmf(r, lam_h), poisson.pmf(r, lam_a))
        rho = -0.10 if is_cup else -0.07
        if lam_h > 0 and lam_a > 0:
            mat[0, 0] = max(1e-6, mat[0, 0] * (1.0 - lam_h * lam_a * rho))
            mat[1, 0] = max(1e-6, mat[1, 0] * (1.0 + lam_a * rho))
            mat[0, 1] = max(1e-6, mat[0, 1] * (1.0 + lam_h * rho))
            mat[1, 1] = max(1e-6, mat[1, 1] * (1.0 - rho))
        mat /= mat.sum()
        exp_total_goals = lam_h + lam_a

    p_home, p_draw, p_away = float(np.tril(mat, -1).sum()), float(np.trace(mat)), float(np.triu(mat, 1).sum())
    tot_goals = np.add.outer(r, r)
    diff_mat = r[:, None] - r[None, :]

    goal_lines = {}
    for line in [0.5, 1.5, 2.5, 3.5, 4.5]:
        p_over = float(mat[tot_goals > line].sum())
        p_under = float(1.0 - p_over)
        od_over = round(max(1.12, (1.0 / max(p_over, 0.04)) * 0.96), 2)
        od_under = round(max(1.12, (1.0 / max(p_under, 0.04)) * 0.96), 2)
        goal_lines[line] = {
            "p_over": p_over, "p_under": p_under,
            "od_over": od_over, "od_under": od_under,
            "ev_over": (p_over * od_over) - 1.0, "ev_under": (p_under * od_under) - 1.0,
        }

    hcap_lines = {}
    for h_line in [-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5]:
        p_h_cov = float(mat[diff_mat + h_line > 0].sum())
        p_a_cov = float(1.0 - p_h_cov)
        hcap_lines[h_line] = {"p_home": p_h_cov, "p_away": p_a_cov}

    def market_card(label: str, p_mod: float) -> dict:
        p_mkt = float(np.clip(p_mod * 0.96 + 0.02 * (1.0 / 3.0), 0.05, 0.90))
        odds = round(max(1.12, (1.0 / max(p_mod, 0.04)) * 0.96), 2)
        return {
            "label": label, "p_model": p_mod, "p_market": p_mkt,
            "delta_pp": (p_mod - p_mkt) * 100.0, "odds": odds, "ev": (p_mod * odds) - 1.0,
        }

    outcome_cards = [
        market_card(f"{home_team} (L)", p_home),
        market_card("Empate (E)", p_draw),
        market_card(f"{away_team} (V)", p_away),
    ]
    best_outcome_idx = int(np.argmax([c["ev"] for c in outcome_cards]))

    p_btts_yes = float(np.clip((1.0 - float(np.sum(mat[0, :]))) * (1.0 - float(np.sum(mat[:, 0]))), 0.08, 0.90))
    flat_idx = np.argsort(mat.ravel())[::-1]
    top_scores = [(f"{divmod(int(idx), max_goals + 1)[0]}-{divmod(int(idx), max_goals + 1)[1]}", float(mat.ravel()[idx]) * 100) for idx in flat_idx[:5]]

    best_oc = outcome_cards[best_outcome_idx]
    fav_pick_market = "Hándicap" if abs(lam_h - lam_a) >= 0.45 else "Resultado"
    fav_pick_label = (
        f"Gana {home_team} (hándicap -0.5)" if (fav_pick_market == "Hándicap" and lam_h >= lam_a)
        else (f"Gana {away_team} (hándicap -0.5)" if fav_pick_market == "Hándicap" else best_oc["label"])
    )
    fav_pick_prob = max(p_home, p_away) if fav_pick_market == "Hándicap" else best_oc["p_model"]
    fav_pick_odds = round(max(1.15, (1.0 / max(fav_pick_prob, 0.05)) * 0.95), 2)
    fav_pick_ev = (fav_pick_prob * fav_pick_odds) - 1.0

    stars = 5 if fav_pick_prob >= 0.78 else 4 if fav_pick_prob >= 0.71 else 3 if fav_pick_prob >= 0.63 else 2
    tags = []
    if fav_pick_prob >= 0.65:
        tags.append("FAVORITO")
    if fav_pick_ev >= 0.03:
        tags.append("VALOR")
    if fav_pick_odds >= 1.85 and fav_pick_prob >= 0.45:
        tags.append("BOMBA")
    if not tags:
        tags.append("FAVORITO")

    alerts = []
    if fav_pick_ev >= 0.03:
        alerts.append(f"💎 Value Bet en {fav_pick_label} (EV {fav_pick_ev*100:+.1f}%)")
    if is_live:
        alerts.append(f"🟠 En vivo ({live_hg}-{live_ag} • min ~{live_min}')")

    return {
        "market": fav_pick_label, "fav_market_type": fav_pick_market,
        "odds": fav_pick_odds, "prob": fav_pick_prob, "ev": fav_pick_ev,
        "stars": stars, "tags": tags, "lam_h": lam_h, "lam_a": lam_a,
        "p_home": p_home, "p_draw": p_draw, "p_away": p_away,
        "exp_total_goals": exp_total_goals, "outcome_cards": outcome_cards,
        "best_outcome_idx": best_outcome_idx, "goal_lines": goal_lines,
        "hcap_lines": hcap_lines, "p_btts": p_btts_yes, "top_scores": top_scores,
        "has_real_hist": has_real_hist, "hist_total": len(df), "h2h_list": h2h_list,
        "odds_comp": build_odds_comparison(fav_pick_label, fav_pick_prob, fav_pick_odds),
        "alerts": alerts,
    }


def compute_transparency_metrics(evaluated_items: list[dict]) -> dict:
    if not evaluated_items:
        return {"n": 0, "brier": None, "roi_pct": None, "hit_rate_pct": None, "cal_df": pd.DataFrame()}
    probs = np.array([float(x["prob"]) for x in evaluated_items], dtype=float)
    outcomes = np.array([1.0 if x["hit"] else 0.0 for x in evaluated_items], dtype=float)
    odds = np.array([float(x["odds"]) for x in evaluated_items], dtype=float)
    brier = float(np.mean((probs - outcomes) ** 2))
    hit_rate_pct = float(np.mean(outcomes) * 100.0)
    roi_pct = float(np.mean(np.where(outcomes == 1.0, odds - 1.0, -1.0)) * 100.0)
    bins = [(0.0, 0.55, "≤55%"), (0.55, 0.65, "55-65%"), (0.65, 0.75, "65-75%"), (0.75, 1.01, "75%+")]
    cal_rows = []
    for lo, hi, lbl in bins:
        mask = (probs >= lo) & (probs < hi)
        if np.any(mask):
            cal_rows.append({"Rango predicho": lbl, "Prob. media": round(float(np.mean(probs[mask]) * 100.0), 1), "Acierto real": round(float(np.mean(outcomes[mask]) * 100.0), 1), "Partidos": int(np.sum(mask))})
    return {"n": len(evaluated_items), "brier": brier, "roi_pct": roi_pct, "hit_rate_pct": hit_rate_pct, "cal_df": pd.DataFrame(cal_rows)}


def render_badges_html(tags: list[str]) -> str:
    mapping = {"FAVORITO": '<span class="badge-fav">★ FAVORITO</span>', "VALOR": '<span class="badge-val">🎯 VALOR</span>', "BOMBA": '<span class="badge-bom">💣 BOMBA</span>'}
    return f'<div class="badges-row">{"".join(mapping[t] for t in tags if t in mapping)}</div>'


def main() -> None:
    for k, v in [("selected_leagues", DEFAULT_LEAGUES.copy()), ("selected_day_idx", 1), ("only_live", False), ("custom_matches", []), ("active_match_key", None), ("risk_profile", "Conservador (@1.15+)")]:
        if k not in st.session_state:
            st.session_state[k] = v

    with st.sidebar:
        st.header("Configuración")
        api_token = st.text_input("API Token (football-data.org)", value=get_secret_or_default("FOOTBALL_DATA_API_KEY"), type="password")
        risk_profile = st.selectbox("Perfil de rentabilidad", ["Conservador (@1.15+)", "Equilibrado (EV + Probabilidad)"], key="risk_profile")
        inj_h = st.slider("Bajas / lesiones Local (%)", 0, 35, 0, 5) / 100.0
        inj_a = st.slider("Bajas / lesiones Visita (%)", 0, 35, 0, 5) / 100.0
        weather_opt = st.selectbox("Clima del partido", ["Normal", "Calor intenso", "Lluvia fuerte / Viento"])
        uploaded_hist = st.file_uploader("Historial H2H propio (CSV / JSON)", type=["csv", "json"])
        df_custom_hist = parse_uploaded_history(uploaded_hist)
        if st.button("🔄 Actualizar datos ahora", use_container_width=True):
            st.cache_data.clear()
            st.rerun()
        selected_leagues = st.multiselect("Filtrar ligas y copas", list(ALL_COMPETITIONS.keys()), key="selected_leagues", format_func=lambda c: ALL_COMPETITIONS[c][0])

    st.markdown(
        """
        <div class="top-brand-bar">
            <div>
                <div class="brand-main">BULLET.io</div>
                <div class="brand-sub">INTELIGENCIA ARTIFICIAL ESPECIALIZADA EN ANÁLISIS DEPORTIVOS</div>
                <div class="brand-formula"><span>Nuestra fórmula del éxito:</span> Estadísticas y cuotas en vivo + modelos Poisson propios + lectura IA.</div>
            </div>
            <div class="right-status-pill">⚡ Análisis Gratis Activo</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    DAYS_ES = ["LUN", "MAR", "MIÉ", "JUE", "VIE", "SÁB", "DOM"]
    now_local = datetime.now(LOCAL_TZ)
    today_local = now_local.date()
    date_options = [today_local + timedelta(days=o) for o in (-1, 0, 1, 2, 3)]
    chosen_date = date_options[st.session_state.selected_day_idx]

    fd_matches = []
    if api_token:
        try:
            fd_matches = fetch_fd_matches(api_token, chosen_date.isoformat(), (chosen_date + timedelta(days=1)).isoformat())
        except Exception as exc:
            st.caption(f"Aviso API: {exc}")

    extra_matches = fetch_free_extra_matches(tuple(selected_leagues), (chosen_date.isoformat(),))
    tsdb_matches = fetch_thesportsdb_day_matches(chosen_date.isoformat())
    omd_fixtures = fetch_open_matchday_fixtures(chosen_date.isoformat())
    dated_cup_matches = build_dated_cup_fixtures(chosen_date.isoformat(), selected_leagues)

    external_sources = fd_matches + extra_matches + tsdb_matches + omd_fixtures
    synced_cup_and_custom = enrich_matches_with_live_scores(dated_cup_matches + st.session_state.custom_matches, external_sources)
    all_matches = external_sources + synced_cup_and_custom
    live_matches = [m for m in all_matches if m.get("status") in ("IN_PLAY", "PAUSED")]

    left_col, right_col = st.columns([1.15, 2.35], gap="large")
    evaluated_log: list[dict] = []
    verified_hits_log: list[dict] = []
    push_alerts_log: list[str] = []
    analyzed_entries: list[dict] = []

    with left_col:
        st.markdown('<div class="panel-box"><div class="panel-title">📅 PARTIDOS DISPONIBLES</div><div class="panel-desc">Elige una liga y toca un partido para analizarlo</div>', unsafe_allow_html=True)
        cols_days = st.columns(5)
        for idx, d in enumerate(date_options):
            lbl = "HOY" if d == today_local else f"{DAYS_ES[d.weekday()]}{d.day}"
            is_act = st.session_state.selected_day_idx == idx and not st.session_state.only_live
            if cols_days[idx].button(lbl, key=f"day_{idx}", use_container_width=True, type="primary" if is_act else "secondary"):
                st.session_state.selected_day_idx = idx
                st.session_state.only_live = False
                st.rerun()
        c_l1, c_l2 = st.columns([1.2, 1.8])
        if c_l1.button(f"🟠 LIVE {len(live_matches)}", use_container_width=True, type="primary" if st.session_state.only_live else "secondary"):
            st.session_state.only_live = not st.session_state.only_live
            st.rerun()
        search_team = c_l2.text_input("Buscar", placeholder="Equipo o liga...", label_visibility="collapsed")
        st.markdown("</div>", unsafe_allow_html=True)

        query = search_team.strip().lower()
        seen_ids: set[str] = set()
        day_matches: list[dict] = []
        for m in all_matches:
            comp_code = m.get("competition", {}).get("code")
            if selected_leagues and comp_code not in selected_leagues:
                continue
            status_val = (m.get("status") or "").upper()
            if status_val in ("POSTPONED", "CANCELLED", "CANCELED", "SUSPENDED"):
                continue
            local_dt = parse_local_dt(m.get("utcDate", ""))
            if st.session_state.only_live and status_val not in ("IN_PLAY", "PAUSED"):
                continue
            if not st.session_state.only_live and (local_dt is None or local_dt.date() != chosen_date):
                continue
            h_name = m.get("homeTeam", {}).get("name") or m.get("homeTeam", {}).get("shortName") or ""
            a_name = m.get("awayTeam", {}).get("name") or m.get("awayTeam", {}).get("shortName") or ""
            comp_title = ALL_COMPETITIONS.get(comp_code or "", (comp_code or "", ""))[0]
            if query and query not in h_name.lower() and query not in a_name.lower() and query not in comp_title.lower():
                continue
            dedup_key = f"{comp_code}_{h_name.lower()}_{a_name.lower()}_{local_dt.strftime('%Y-%m-%d') if local_dt else ''}"
            if dedup_key in seen_ids:
                continue
            seen_ids.add(dedup_key)
            day_matches.append(m)

        grouped: dict[str, list[dict]] = {}
        for m in day_matches:
            grouped.setdefault(m.get("competition", {}).get("code") or "OTRO", []).append(m)

        for comp_code, matches_in_comp in grouped.items():
            title, _ = ALL_COMPETITIONS.get(comp_code, (comp_code, ""))
            with st.expander(f"{title} ({len(matches_in_comp)})", expanded=len(grouped) <= 4):
                df_hist, sources_used = fetch_finished_by_comp_with_meta(comp_code, api_token)
                is_cup = comp_code in CUP_CODES
                for m in matches_in_comp:
                    h_name = m.get("homeTeam", {}).get("shortName") or m.get("homeTeam", {}).get("name") or "Local"
                    a_name = m.get("awayTeam", {}).get("shortName") or m.get("awayTeam", {}).get("name") or "Visita"
                    h_crest, a_crest = m.get("homeTeam", {}).get("crest") or "", m.get("awayTeam", {}).get("crest") or ""
                    status = str(m.get("status") or "TIMED").upper()
                    local_dt = parse_local_dt(m.get("utcDate", ""))
                    ft = m.get("score", {}).get("fullTime", {})
                    hg_val, ag_val = int(ft.get("home") or 0), int(ft.get("away") or 0)
                    elapsed_min = ((now_local - local_dt).total_seconds() / 60.0) if local_dt else 0.0
                    is_finished = any(k in status for k in ("FINISHED", "FT", "FINAL", "AWARDED")) or (elapsed_min >= 1.0 and (hg_val + ag_val) > 0 and status not in ("TIMED", "SCHEDULED"))
                    is_live_match = (not is_finished) and (status in ("IN_PLAY", "PAUSED") or (0.0 < elapsed_min < 120.0 and (hg_val + ag_val) > 0))
                    h2h_list = fetch_h2h_last_5(h_name, a_name, df_hist, df_custom_hist)
                    pred = analyze_match_poisson(df_hist, h2h_list, h_name, a_name, is_cup=is_cup, risk_profile=risk_profile, is_live=is_live_match, live_hg=hg_val, live_ag=ag_val, live_min=int(np.clip(elapsed_min, 1, 90)), injury_home_penalty=inj_h, injury_away_penalty=inj_a, weather_impact=weather_opt)
                    h_form, h_rest = compute_team_form_and_rest(df_hist, h_name, chosen_date.isoformat())
                    a_form, a_rest = compute_team_form_and_rest(df_hist, a_name, chosen_date.isoformat())
                    radiography = build_radiography(h_name, a_name, h_form, a_form, pred["lam_h"], pred["lam_a"], pred["exp_total_goals"])

                    top1_hit = evaluate_market_hit(pred["market"], hg_val, ag_val) if is_finished else None
                    if is_finished:
                        evaluated_log.append({"prob": pred["prob"], "odds": pred["odds"], "hit": bool(top1_hit)})
                        if top1_hit:
                            verified_hits_log.append({"comp": title, "h_name": h_name, "a_name": a_name, "hg": hg_val, "ag": ag_val, "pick": pred["market"], "odds": pred["odds"]})
                    for al in pred["alerts"]:
                        push_alerts_log.append(f"<b>{html.escape(h_name)} vs {html.escape(a_name)}:</b> {html.escape(al)}")

                    m_key = f"{m.get('id', '')}_{h_name}_{a_name}"
                    time_lbl = f"FT {hg_val}-{ag_val}" if is_finished else (f"LIVE {hg_val}-{ag_val}" if is_live_match else (local_dt.strftime("%H:%M") if local_dt else "--:--"))
                    analyzed_entries.append({
                        "key": m_key, "comp_title": title, "h_name": h_name, "a_name": a_name,
                        "h_crest": h_crest, "a_crest": a_crest, "time_lbl": time_lbl,
                        "is_finished": is_finished, "top1_hit": top1_hit, "pred": pred,
                        "h_form": h_form, "h_rest": h_rest, "a_form": a_form, "a_rest": a_rest,
                        "radiography": radiography, "sources_used": sources_used,
                    })
                    if st.button(f"{time_lbl} • {h_name} vs {a_name}", key=f"left_{m_key}", use_container_width=True, type="primary" if st.session_state.active_match_key == m_key else "secondary"):
                        st.session_state.active_match_key = m_key
                        st.rerun()

    with right_col:
        selected = next((e for e in analyzed_entries if e["key"] == st.session_state.active_match_key), None)
        if selected is None:
            st.markdown('<div class="empty-stage"><div class="empty-bolt">⚡</div><div style="font-size:15px;font-weight:700;color:#cbd5e1;">Selecciona un partido para ver su radiografía completa</div><div style="font-size:12px;margin-top:6px;">Forma reciente, probabilidad modelo vs. mercado, líneas de goles/hándicap y pick favorito.</div></div>', unsafe_allow_html=True)
        else:
            p = selected["pred"]
            st.markdown('<div class="panel-box">', unsafe_allow_html=True)
            st.markdown(f'<div style="font-size:20px;font-weight:900;color:#fff;">📊 Pronóstico Estadístico: {html.escape(selected["h_name"])} vs {html.escape(selected["a_name"])}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="radiography-box">{html.escape(selected["radiography"])}</div>', unsafe_allow_html=True)
            st.caption(f"Cuotas estimadas el {now_local.strftime('%d/%m, %H:%M')} · Pueden variar según la casa de apuestas.")

            h_crest_html = f'<img class="feat-crest" src="{html.escape(selected["h_crest"])}" alt="">' if selected["h_crest"] else ""
            a_crest_html = f'<img class="feat-crest" src="{html.escape(selected["a_crest"])}" alt="">' if selected["a_crest"] else ""
            st.markdown(
                f'<div class="form-card"><div style="font-size:12px;font-weight:800;color:#cbd5e1;margin-bottom:6px;">📊 FORMA RECIENTE (últimos 5)</div>'
                f'<div class="form-row"><div class="form-team">{h_crest_html}<span>{html.escape(selected["h_name"])}</span></div>{render_form_pills_html(selected["h_form"])}</div>'
                f'<div class="form-row"><div class="form-team">{a_crest_html}<span>{html.escape(selected["a_name"])}</span></div>{render_form_pills_html(selected["a_form"])}</div></div>',
                unsafe_allow_html=True,
            )

            pct_h, pct_d, pct_a = p["p_home"] * 100.0, p["p_draw"] * 100.0, p["p_away"] * 100.0
            st.markdown('<div style="font-size:12px;font-weight:800;color:#94a3b8;letter-spacing:0.6px;">PROBABILIDAD DEL MODELO (1X2)</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="prob-bar">'
                f'<div class="prob-seg" style="width:{max(pct_h,8):.1f}%;background:#2563eb;">{pct_h:.0f}%</div>'
                f'<div class="prob-seg" style="width:{max(pct_d,8):.1f}%;background:#475569;">{pct_d:.0f}%</div>'
                f'<div class="prob-seg" style="width:{max(pct_a,8):.1f}%;background:#ea580c;">{pct_a:.0f}%</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            oc_cols = st.columns(3)
            for idx_c, card in enumerate(p["outcome_cards"]):
                with oc_cols[idx_c]:
                    is_best = idx_c == p["best_outcome_idx"]
                    ev_cls = "ev-pill-pos" if card["ev"] >= 0 else "ev-pill-neg"
                    delta_arrow = "↑" if card["delta_pp"] >= 0 else "↓"
                    best_html = '<div class="best-tag">MAYOR VALOR</div>' if is_best else ""
                    st.markdown(
                        f'<div class="val-card{" best-val" if is_best else ""}">'
                        f'{best_html}<div style="font-weight:800;font-size:14px;color:#fff;">{html.escape(card["label"])}</div>'
                        f'<div class="val-line"><span>Modelo</span><strong>{card["p_model"]*100:.1f}%</strong></div>'
                        f'<div class="val-line"><span>Mercado</span><strong>{card["p_market"]*100:.1f}% {delta_arrow}{abs(card["delta_pp"]):.1f}</strong></div>'
                        f'<div class="val-line"><span>Cuota</span><strong>{card["odds"]:.2f}</strong></div>'
                        f'<div class="val-line"><span>VALOR</span><span class="{ev_cls}">{card["ev"]*100:+.1f}%</span></div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

            st.markdown("#### ⚽ Goles del partido (selector interactivo)")
            goal_line = st.select_slider("Línea de goles", options=[0.5, 1.5, 2.5, 3.5, 4.5], value=2.5, key="goal_slider")
            gl = p["goal_lines"][goal_line]
            g1, g2 = st.columns(2)
            g1.metric(f"MENOS DE {goal_line}", f"{gl['p_under']*100:.0f}%", delta=f"Cuota {gl['od_under']:.2f} • EV {gl['ev_under']*100:+.1f}%")
            g2.metric(f"MÁS DE {goal_line}", f"{gl['p_over']*100:.0f}%", delta=f"Cuota {gl['od_over']:.2f} • EV {gl['ev_over']*100:+.1f}%")

            st.markdown("#### 🛡️ Hándicap (selector interactivo)")
            h_line = st.select_slider("Línea de hándicap local", options=[-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5], value=-0.5, key="hcap_slider")
            hl = p["hcap_lines"][h_line]
            hc1, hc2 = st.columns(2)
            hc1.metric(f"{selected['h_name']} ({h_line:+.1f})", f"{hl['p_home']*100:.1f}%")
            hc2.metric(f"{selected['a_name']} ({-h_line:+.1f})", f"{hl['p_away']*100:.1f}%")

            conf_lbl = "Alta confianza" if p["prob"] >= 0.65 else "Confianza moderada"
            st.markdown(
                f'<div class="pick-fav-box"><div class="pick-fav-top"><div><span class="pick-fav-badge">✓ PICK FAVORITO</span><span class="conf-badge">{conf_lbl}</span></div><div class="odds-chip">Cuota {p["odds"]:.2f}</div></div>'
                f'<div style="font-size:13px;color:#cbd5e1;">Mercado: <b>{html.escape(p["fav_market_type"])}</b> &nbsp;|&nbsp; Pick: <b>{html.escape(p["market"])}</b> &nbsp;|&nbsp; Prob. estimada: <b style="color:#4ade80;">{p["prob"]*100:.1f}%</b></div></div>',
                unsafe_allow_html=True,
            )
            st.caption(f"BTTS Sí: {p['p_btts']*100:.0f}% | Marcadores: {', '.join(f'{sc} ({pct:.1f}%)' for sc, pct in p['top_scores'])} | Fuentes: {', '.join(selected['sources_used'])}")
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown(f'<div class="featured-header"><span>⚡ PRONÓSTICOS DESTACADOS ({len(analyzed_entries)})</span><span>{chosen_date.strftime("%d/%m/%Y")}</span></div>', unsafe_allow_html=True)
        if analyzed_entries:
            f_cols = st.columns(3)
            for idx_f, item in enumerate(analyzed_entries[:6]):
                with f_cols[idx_f % 3]:
                    act_cls = " active" if item["key"] == st.session_state.active_match_key else ""
                    st.markdown(
                        f'<div class="feat-card{act_cls}">{render_badges_html(item["pred"]["tags"])}<div class="feat-league">{html.escape(item["comp_title"])}</div>'
                        f'<div class="feat-team"><span>{html.escape(item["h_name"])}</span></div><div class="feat-team"><span>{html.escape(item["a_name"])}</span></div>'
                        f'<div class="feat-foot"><span>{html.escape(item["time_lbl"])}</span><span>CONSULTAR →</span></div></div>',
                        unsafe_allow_html=True,
                    )
                    if st.button(f"Analizar #{idx_f+1}", key=f"feat_{item['key']}", use_container_width=True):
                        st.session_state.active_match_key = item["key"]
                        st.rerun()

    st.markdown("---")
    st.subheader("✅ Aciertos Verificados de la Jornada (Solo Resultados Reales)")
    if verified_hits_log:
        hit_cols = st.columns(3)
        for idx_h, h_item in enumerate(verified_hits_log[:6]):
            with hit_cols[idx_h % 3]:
                st.markdown(
                    f'<div class="feat-card"><div class="badges-row"><span class="badge-fav">✓ ACERTADO</span></div>'
                    f'<div class="feat-league">{html.escape(h_item["comp"])}</div>'
                    f'<div class="feat-team">{html.escape(h_item["h_name"])} <b>{h_item["hg"]}</b></div>'
                    f'<div class="feat-team">{html.escape(h_item["a_name"])} <b>{h_item["ag"]}</b></div>'
                    f'<div class="feat-foot"><span>{html.escape(h_item["pick"])}</span><span>cuota {h_item["odds"]:.2f}</span></div></div>',
                    unsafe_allow_html=True,
                )
    else:
        st.caption("Aún no hay aciertos verificados en partidos finalizados de la fecha seleccionada.")

    st.subheader("📊 Transparencia del Modelo (Calibración, Brier & ROI)")
    t_metrics = compute_transparency_metrics(evaluated_log)
    if t_metrics["n"] > 0:
        m1, m2, m3 = st.columns(3)
        m1.metric("Brier Score", f"{t_metrics['brier']:.3f}")
        m2.metric("ROI Público", f"{t_metrics['roi_pct']:+.1f}%")
        m3.metric("Acierto Top #1", f"{t_metrics['hit_rate_pct']:.1f}% ({t_metrics['n']})")
        if not t_metrics["cal_df"].empty:
            st.bar_chart(t_metrics["cal_df"].set_index("Rango predicho")[["Prob. media", "Acierto real"]])
    else:
        st.caption("Sin partidos finalizados evaluados todavía en esta fecha.")

    if push_alerts_log:
        st.subheader("🔔 Alertas Push Activas")
        for alert_html in push_alerts_log[:6]:
            st.markdown(f'<div class="alert-banner">{alert_html}</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
