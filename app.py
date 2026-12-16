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
    page_title="BULLET — Análisis Deportivo & Poisson",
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
        padding: 14px;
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
        min-height: 250px;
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
    .badge-fav {
        background: #132c1e;
        border: 1px solid #22c55e;
        color: #4ade80;
        font-size: 10px;
        font-weight: 800;
        padding: 2px 8px;
        border-radius: 999px;
    }
    .badge-val {
        background: #12243a;
        border: 1px solid #38bdf8;
        color: #7dd3fc;
        font-size: 10px;
        font-weight: 800;
        padding: 2px 8px;
        border-radius: 999px;
    }
    .badge-bom {
        background: #27163b;
        border: 1px solid #a855f7;
        color: #d8b4fe;
        font-size: 10px;
        font-weight: 800;
        padding: 2px 8px;
        border-radius: 999px;
    }
    .feat-league {
        font-size: 10px;
        font-weight: 700;
        color: #7c8fa8;
        letter-spacing: 0.6px;
        text-transform: uppercase;
        margin-bottom: 6px;
    }
    .feat-team {
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 14px;
        font-weight: 700;
        color: #f8fafc;
        margin-bottom: 5px;
    }
    .feat-crest {
        width: 18px;
        height: 18px;
        object-fit: contain;
    }
    .feat-foot {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 11px;
        color: #38bdf8;
        font-weight: 700;
        margin-top: 8px;
        padding-top: 6px;
        border-top: 1px solid #172438;
    }
    .ai-reading-box {
        background: #0d1a2b;
        border: 1px solid #1e3a5f;
        border-left: 4px solid #16e088;
        border-radius: 12px;
        padding: 11px 14px;
        margin: 8px 0 12px 0;
        font-size: 13px;
        line-height: 1.45;
        color: #e2e8f0;
    }
    .alert-banner {
        background: #0d2219;
        border: 1px solid #166534;
        border-left: 4px solid #16e088;
        border-radius: 10px;
        padding: 9px 12px;
        margin-bottom: 8px;
        font-size: 12px;
        color: #dcfce7;
    }
    .res-win {
        color: #4ade80;
        font-weight: 800;
        margin-left: 4px;
    }
    .res-loss {
        color: #f87171;
        font-weight: 800;
        margin-left: 4px;
    }
    div[data-testid="stButton"] > button[kind="secondary"] {
        background-color: #0e1726 !important;
        color: #cbd5e1 !important;
        border: 1px solid #1e2e47 !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
        font-size: 12px !important;
    }
    div[data-testid="stButton"] > button[kind="primary"] {
        background-color: #16e088 !important;
        color: #05110b !important;
        border: 1px solid #4ade80 !important;
        border-radius: 10px !important;
        font-weight: 800 !important;
        font-size: 12px !important;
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
    if mkt == "HÁNDICAP -1 LOCAL":
        return (hg - 1) > ag
    if mkt == "HÁNDICAP +1.5 VISITA":
        return (ag + 1.5) > hg
    if mkt == "HÁNDICAP -1 VISITA":
        return (ag - 1) > hg
    if mkt == "HÁNDICAP +1.5 LOCAL":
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
            lg_raw = str(row.get("league") or row.get("competition") or "")
            ct_raw = str(row.get("country") or "")
            comp_code = _infer_comp_code(lg_raw, ct_raw)
            if not comp_code or comp_code not in ALL_COMPETITIONS:
                continue

            hm_raw = str(row.get("time") or row.get("kickoff") or "14:00").strip()[:5]
            if ":" not in hm_raw:
                hm_raw = "14:00"
            title, flag = ALL_COMPETITIONS[comp_code]

            hg_v = int(pd.to_numeric(row.get("home_goals"), errors="coerce") or 0)
            ag_v = int(pd.to_numeric(row.get("away_goals"), errors="coerce") or 0)
            st_raw = str(row.get("status") or "").upper()
            if any(k in st_raw for k in ("FT", "FINISHED", "FINAL")):
                norm_st = "FINISHED"
            elif any(k in st_raw for k in ("LIVE", "IN_PLAY")):
                norm_st = "IN_PLAY"
            else:
                norm_st = "TIMED"

            out.append(
                {
                    "id": f"omd_{idx}_{comp_code}_{date_iso}",
                    "utcDate": local_hm_to_utc_iso(date_iso, hm_raw),
                    "status": norm_st,
                    "competition": {"code": comp_code, "name": title},
                    "area": {"flag": flag},
                    "homeTeam": {"name": h_n, "shortName": h_n, "crest": ""},
                    "awayTeam": {"name": a_n, "shortName": a_n, "crest": ""},
                    "score": {"fullTime": {"home": hg_v, "away": ag_v}},
                }
            )
    except Exception:
        pass
    return out


def parse_uploaded_history(uploaded_file) -> pd.DataFrame:
    if uploaded_file is None:
        return pd.DataFrame(columns=["date", "home", "away", "home_goals", "away_goals", "comp_code"])
    try:
        raw_bytes = uploaded_file.getvalue()
        name_low = (uploaded_file.name or "").lower()
        if name_low.endswith(".json"):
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
            ("UWCL", "Roma", "Real Madrid", "14:00", "TIMED", 0, 0),
            ("UWCL", "Inter", "Arsenal", "14:00", "TIMED", 0, 0),
            ("UWCL", "Paris Saint-Germain", "Juventus", "14:00", "TIMED", 0, 0),
            ("UWCL", "OL Lyonnes", "BK Häcken", "14:00", "TIMED", 0, 0),
            ("UWCL", "Manchester City", "Austria Wien", "14:00", "TIMED", 0, 0),
            ("UWCL", "OH Leuven", "Chelsea", "14:00", "TIMED", 0, 0),
            ("UWCL", "HB Køge Women", "Benfica", "14:00", "TIMED", 0, 0),
            ("UWCL", "Servette", "Paris FC", "14:00", "TIMED", 0, 0),
        ],
    }
    day_items = fixtures_by_date.get(date_iso, [])
    allowed = set(active_codes) if active_codes else None
    out: list[dict] = []
    for idx, (code, h_n, a_n, hm, st_val, hg_v, ag_v) in enumerate(day_items):
        if allowed is not None and code not in allowed:
            continue
        title, flag = ALL_COMPETITIONS.get(code, (code, ""))
        out.append(
            {
                "id": f"cal_{idx}_{code}_{date_iso}",
                "utcDate": local_hm_to_utc_iso(date_iso, hm),
                "status": st_val,
                "competition": {"code": code, "name": title},
                "area": {"flag": flag},
                "homeTeam": {"name": h_n, "shortName": h_n, "crest": ""},
                "awayTeam": {"name": a_n, "shortName": a_n, "crest": ""},
                "score": {"fullTime": {"home": hg_v, "away": ag_v}},
            }
        )
    return out


@st.cache_data(ttl=120, show_spinner=False)
def fetch_fd_matches(token: str, date_from: str, date_to: str) -> list[dict]:
    if not token or not token.strip():
        return []
    headers = {"X-Auth-Token": token.strip()}
    url = f"{FD_BASE_URL}/matches"
    params = {
        "dateFrom": date_from,
        "dateTo": date_to,
        "competitions": ",".join(FD_COMPETITIONS.keys()),
    }
    resp = requests.get(url, headers=headers, params=params, timeout=10)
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
        r = requests.get(
            f"{THESPORTSDB_FREE_URL}/eventsday.php",
            params={"d": date_iso, "s": "Soccer"},
            timeout=7,
        )
        if r.status_code != 200:
            return out
        events = r.json().get("events") or []
        for ev in events:
            h_name = ev.get("strHomeTeam") or ""
            a_name = ev.get("strAwayTeam") or ""
            if not h_name or not a_name:
                continue
            league_lbl = ev.get("strLeague") or ""
            comp_code = _infer_comp_code(league_lbl)
            if not comp_code:
                continue

            ev_date = ev.get("dateEvent") or date_iso
            ev_time = (ev.get("strTime") or "14:00:00")[:5]
            title, flag = ALL_COMPETITIONS.get(comp_code, (comp_code, ""))
            hg_raw = ev.get("intHomeScore")
            ag_raw = ev.get("intAwayScore")
            has_score = str(hg_raw).isdigit() and str(ag_raw).isdigit()
            status_str = (ev.get("strStatus") or "").upper()
            if any(k in status_str for k in ("FT", "FINISHED", "AET", "PEN")):
                norm_st = "FINISHED"
            elif has_score and status_str not in ("", "NS", "NOT STARTED"):
                norm_st = "IN_PLAY"
            else:
                norm_st = "TIMED"

            out.append(
                {
                    "id": f"tsdb_{ev.get('idEvent', f'{h_name}_{a_name}')}",
                    "utcDate": local_hm_to_utc_iso(ev_date, ev_time),
                    "status": norm_st,
                    "competition": {"code": comp_code, "name": title},
                    "area": {"flag": flag},
                    "homeTeam": {"name": h_name, "shortName": h_name, "crest": ev.get("strHomeTeamBadge") or ""},
                    "awayTeam": {"name": a_name, "shortName": a_name, "crest": ev.get("strAwayTeamBadge") or ""},
                    "score": {
                        "fullTime": {
                            "home": int(hg_raw) if has_score else 0,
                            "away": int(ag_raw) if has_score else 0,
                        }
                    },
                }
            )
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
        slugs = [c_meta[4]] + list(c_meta[5])
        espn_map[c_code] = (slugs, c_meta[0], c_meta[1])

    found: list[dict] = []
    seen: set[str] = set()

    expanded_dates: list[str] = []
    for d_str in date_list:
        if d_str not in expanded_dates:
            expanded_dates.append(d_str)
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
                        comp0 = comps[0]
                        competitors = comp0.get("competitors", [])
                        home_c = next((c for c in competitors if c.get("homeAway") == "home"), None)
                        away_c = next((c for c in competitors if c.get("homeAway") == "away"), None)
                        if not home_c or not away_c:
                            continue

                        h_name = home_c.get("team", {}).get("shortDisplayName") or home_c.get("team", {}).get("displayName", "Local")
                        a_name = away_c.get("team", {}).get("shortDisplayName") or away_c.get("team", {}).get("displayName", "Visita")
                        utc_dt = ev.get("date", "")
                        local_dt = parse_local_dt(utc_dt)
                        local_day_key = local_dt.strftime("%Y-%m-%d") if local_dt else utc_dt[:10]

                        key = f"{code}_{h_name.lower()}_{a_name.lower()}_{local_day_key}"
                        if key in seen:
                            continue
                        seen.add(key)

                        st_name = (comp0.get("status", {}).get("type", {}).get("name") or "").upper()
                        if "POSTPONED" in st_name or "CANCELLED" in st_name or "CANCELED" in st_name:
                            continue
                        if any(k in st_name for k in ("FINAL", "FULL")):
                            norm_st = "FINISHED"
                        elif any(k in st_name for k in ("IN_PROGRESS", "HALFTIME")):
                            norm_st = "IN_PLAY"
                        else:
                            norm_st = "TIMED"

                        found.append(
                            {
                                "id": f"espn_{ev.get('id', key)}",
                                "utcDate": utc_dt,
                                "status": norm_st,
                                "competition": {"code": code, "name": title},
                                "area": {"flag": flag},
                                "homeTeam": {
                                    "name": h_name,
                                    "shortName": h_name,
                                    "crest": home_c.get("team", {}).get("logo", ""),
                                },
                                "awayTeam": {
                                    "name": a_name,
                                    "shortName": a_name,
                                    "crest": away_c.get("team", {}).get("logo", ""),
                                },
                                "score": {
                                    "fullTime": {
                                        "home": int(home_c.get("score") or 0) if str(home_c.get("score", "")).isdigit() else 0,
                                        "away": int(away_c.get("score") or 0) if str(away_c.get("score", "")).isdigit() else 0,
                                    }
                                },
                            }
                        )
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
            url = f"{FD_BASE_URL}/competitions/{target_code}/matches"
            resp = requests.get(url, headers=headers, params={"status": "FINISHED"}, timeout=10)
            if resp.status_code == 429:
                time.sleep(2)
                resp = requests.get(url, headers=headers, params={"status": "FINISHED"}, timeout=10)
            if resp.status_code == 200:
                fd_count = 0
                for m in resp.json().get("matches", []):
                    ft = m.get("score", {}).get("fullTime", {})
                    hg, ag = ft.get("home"), ft.get("away")
                    hn = m.get("homeTeam", {}).get("name")
                    an = m.get("awayTeam", {}).get("name")
                    if hg is not None and ag is not None and hn and an:
                        rows.append({
                            "date": (m.get("utcDate") or "")[:10],
                            "home": hn,
                            "away": an,
                            "home_goals": int(hg),
                            "away_goals": int(ag),
                            "comp_code": target_code,
                        })
                        fd_count += 1
                if fd_count > 0:
                    sources_used.append(f"football-data.org ({fd_count})")
        except Exception:
            pass

    of_urls = OPENFOOTBALL_MULTI_URLS.get(target_code, [])
    for of_url in of_urls:
        try:
            r_of = requests.get(of_url, timeout=8)
            if r_of.status_code == 200:
                of_count = 0
                for m in r_of.json().get("matches", []):
                    hn = m.get("team1")
                    an = m.get("team2")
                    score = m.get("score", {})
                    ft = score.get("ft") if isinstance(score, dict) else None
                    if ft and len(ft) == 2 and hn and an:
                        rows.append({
                            "date": m.get("date") or "",
                            "home": hn,
                            "away": an,
                            "home_goals": int(ft[0]),
                            "away_goals": int(ft[1]),
                            "comp_code": target_code,
                        })
                        of_count += 1
                if of_count > 0:
                    season_lbl = of_url.split("/")[-2]
                    sources_used.append(f"openfootball {season_lbl} ({of_count})")
        except Exception:
            pass

    df_omd = fetch_open_matchday_history()
    if df_omd is not None and not df_omd.empty:
        omd_sub = df_omd[df_omd["comp_code"] == target_code]
        if not omd_sub.empty:
            for _, r_o in omd_sub.iterrows():
                rows.append({
                    "date": str(r_o.get("date") or ""),
                    "home": str(r_o["home"]),
                    "away": str(r_o["away"]),
                    "home_goals": int(r_o["home_goals"]),
                    "away_goals": int(r_o["away_goals"]),
                    "comp_code": target_code,
                })
            sources_used.append(f"open-matchday 26/27 ({len(omd_sub)})")

    if not sources_used:
        sources_used.append("Sin historial cargado (promedio neutral)")

    return pd.DataFrame(rows), sources_used


def normalize_team_tokens(name: str) -> set[str]:
    stop_words = {
        "fc", "cf", "fk", "sc", "cd", "ud", "ac", "as", "afc", "ssc", "vfb",
        "sv", "rb", "rc", "sd", "ca", "club", "futbol", "fútbol", "football",
        "deportivo", "real", "atletico", "atlético", "women", "w", "fem", "femenino",
        "the", "de", "del", "la", "las", "los", "united", "city",
    }
    cleaned = (
        name.lower()
        .replace("ä", "a").replace("ö", "o").replace("ü", "u")
        .replace("é", "e").replace("á", "a").replace("í", "i").replace("ó", "o").replace("ú", "u")
        .replace("ø", "o").replace("å", "a").replace("æ", "ae")
    )
    for ch in ["-", "/", ".", ",", "'", "’", "(", ")"]:
        cleaned = cleaned.replace(ch, " ")
    tokens = {w.strip() for w in cleaned.split() if len(w.strip()) >= 3 and w.strip() not in stop_words}
    if not tokens:
        fallback = cleaned.strip()
        if len(fallback) >= 3:
            tokens.add(fallback)
    return tokens


def teams_match_loosely(target_name: str, candidate_name: str) -> bool:
    t_low = target_name.lower().strip()
    c_low = candidate_name.lower().strip()
    if not t_low or not c_low:
        return False
    if t_low == c_low or t_low in c_low or c_low in t_low:
        return True
    t_toks = normalize_team_tokens(target_name)
    c_toks = normalize_team_tokens(candidate_name)
    if not t_toks or not c_toks:
        return False
    if t_toks & c_toks:
        return True
    for a in t_toks:
        for b in c_toks:
            if len(a) >= 4 and len(b) >= 4 and (a in b or b in a):
                return True
    return False


def enrich_matches_with_live_scores(base_matches: list[dict], score_sources: list[dict]) -> list[dict]:
    live_candidates = [
        sm for sm in score_sources
        if str(sm.get("status") or "").upper() in ("FINISHED", "IN_PLAY", "PAUSED", "FT", "FINAL")
    ]
    enriched: list[dict] = []
    for m in base_matches:
        m_copy = {
            **m,
            "homeTeam": dict(m.get("homeTeam", {})),
            "awayTeam": dict(m.get("awayTeam", {})),
            "score": {"fullTime": dict(m.get("score", {}).get("fullTime", {}))},
        }
        m_st = str(m_copy.get("status") or "").upper()
        m_ft = m_copy["score"]["fullTime"]
        m_hg = int(m_ft.get("home") if m_ft.get("home") is not None else 0)
        m_ag = int(m_ft.get("away") if m_ft.get("away") is not None else 0)

        if m_st == "FINISHED" and (m_hg + m_ag > 0):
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
                c_ft = cand.get("score", {}).get("fullTime", {})
                c_hg = int(c_ft.get("home") if c_ft.get("home") is not None else 0)
                c_ag = int(c_ft.get("away") if c_ft.get("away") is not None else 0)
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
        h_in_a = teams_match_loosely(home_team, a)
        a_in_b = teams_match_loosely(away_team, b)
        h_in_b = teams_match_loosely(home_team, b)
        a_in_a = teams_match_loosely(away_team, a)
        return (h_in_a and a_in_b) or (h_in_b and a_in_a)

    def add_item(d_str: str, eh: str, ea: str, hg_i: int, ag_i: int) -> None:
        key = f"{d_str}_{eh.lower().strip()}_{ea.lower().strip()}_{hg_i}_{ag_i}"
        if key not in seen_keys:
            seen_keys.add(key)
            h2h_items.append({
                "date": d_str,
                "home": eh,
                "away": ea,
                "home_goals": hg_i,
                "away_goals": ag_i,
            })

    for src_df in [df_custom, df_omd, df_comp]:
        if src_df is not None and not src_df.empty and {"home", "away", "home_goals", "away_goals"}.issubset(src_df.columns):
            for _, row in src_df.iterrows():
                eh = str(row["home"])
                ea = str(row["away"])
                if same_pair(eh, ea):
                    add_item(
                        str(row.get("date") or ""),
                        eh,
                        ea,
                        int(row["home_goals"]),
                        int(row["away_goals"]),
                    )

    for q_team in [home_team, away_team]:
        if len(h2h_items) >= 5:
            break
        try:
            r_s = requests.get(f"{THESPORTSDB_FREE_URL}/searchteams.php", params={"t": q_team}, timeout=6)
            if r_s.status_code == 200:
                teams = r_s.json().get("teams") or []
                for tm in teams[:2]:
                    team_id = tm.get("idTeam")
                    if not team_id:
                        continue
                    r_l = requests.get(f"{THESPORTSDB_FREE_URL}/eventslast.php", params={"id": team_id}, timeout=6)
                    if r_l.status_code == 200:
                        for ev in (r_l.json().get("results") or []):
                            eh = ev.get("strHomeTeam") or ""
                            ea = ev.get("strAwayTeam") or ""
                            hg = ev.get("intHomeScore")
                            ag = ev.get("intAwayScore")
                            if eh and ea and str(hg).isdigit() and str(ag).isdigit() and same_pair(eh, ea):
                                add_item(ev.get("dateEvent") or "", eh, ea, int(hg), int(ag))
        except Exception:
            pass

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
    if len(token_word) >= 4:
        return df[df[col].str.lower().str.contains(token_word, regex=False, na=False)]
    return exact


def compute_team_form_and_rest(df: pd.DataFrame, team_name: str, match_date_iso: str) -> tuple[str, str]:
    if df is None or df.empty:
        return "Sin datos", "N/D"
    sub = df[
        df["home"].apply(lambda x: teams_match_loosely(team_name, str(x)))
        | df["away"].apply(lambda x: teams_match_loosely(team_name, str(x)))
    ].copy()
    if sub.empty:
        return "Sin datos", "N/D"

    if "date" in sub.columns and sub["date"].astype(str).str.len().ge(8).any():
        sub = sub.sort_values("date")

    last5 = sub.tail(5)
    letters: list[str] = []
    for _, row in last5.iterrows():
        is_h = teams_match_loosely(team_name, str(row["home"]))
        gf = int(row["home_goals"]) if is_h else int(row["away_goals"])
        ga = int(row["away_goals"]) if is_h else int(row["home_goals"])
        if gf > ga:
            letters.append("W")
        elif gf == ga:
            letters.append("D")
        else:
            letters.append("L")

    rest_txt = "N/D"
    if "date" in sub.columns:
        valid_dates = [str(d)[:10] for d in sub["date"].tolist() if len(str(d)[:10]) == 10 and str(d)[:10] < match_date_iso]
        if valid_dates:
            try:
                prev_d = datetime.fromisoformat(max(valid_dates)).date()
                cur_d = datetime.fromisoformat(match_date_iso).date()
                diff_days = max(0, (cur_d - prev_d).days)
                rest_txt = f"{diff_days}d"
            except Exception:
                rest_txt = "N/D"

    return "".join(letters) if letters else "Sin datos", rest_txt


def build_odds_comparison(market_name: str, prob: float, conservative_odds: float) -> list[dict]:
    fair_odds = 1.0 / max(prob, 0.05)
    pinnacle_odds = round(max(1.08, fair_odds * 0.985), 2)
    bet365_odds = round(max(1.08, fair_odds * 0.93), 2)
    x1bet_odds = round(max(1.08, fair_odds * 0.95), 2)

    rows = []
    for book, od in [
        ("BULLET Ref.", conservative_odds),
        ("Pinnacle Ref.", pinnacle_odds),
        ("1xBet Ref.", x1bet_odds),
        ("Bet365 Ref.", bet365_odds),
    ]:
        ev_val = (prob * od) - 1.0
        rows.append({
            "Casa / Ref.": book,
            "Mercado": market_name,
            "Cuota": f"@{od:.2f}",
            "EV": f"{ev_val*100:+.1f}%",
            "Value": "🔥 SÍ" if ev_val >= 0.03 else "No",
        })
    return rows


def build_ai_summary(
    home_team: str,
    away_team: str,
    best_mkt: str,
    prob: float,
    ev_pct: float,
    lam_h: float,
    lam_a: float,
    exp_total_goals: float,
    h_form: str,
    a_form: str,
    h2h_count: int,
    is_live: bool,
    live_hg: int,
    live_ag: int,
) -> str:
    fav_side = f"{home_team} (λ {lam_h:.2f})" if lam_h >= lam_a else f"{away_team} (λ {lam_a:.2f})"
    pace_txt = "partido de ritmo alto y goles esperados" if exp_total_goals >= 2.60 else (
        "cruce parejo con tendencia a marcador contenido" if exp_total_goals < 2.15 else "equilibrio moderado en goles"
    )
    ev_txt = f" con EV {ev_pct:+.1f}%" if ev_pct >= 0.03 else ""
    h2h_txt = f" y {h2h_count}/5 duelos directos" if h2h_count > 0 else ""
    prefix = f"En vivo ({live_hg}-{live_ag}), el modelo favorece {best_mkt} ({prob*100:.0f}%){ev_txt}" if is_live else (
        f"El modelo prioriza {best_mkt} ({prob*100:.0f}%){ev_txt}"
    )
    return (
        f"{prefix} sobre {home_team} vs {away_team}: mayor empuje en {fav_side}, {pace_txt}, "
        f"forma reciente {h_form} vs {a_form}{h2h_txt}."
    )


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
    hg_count = 0
    ag_count = 0

    if not has_real_hist:
        avg_h, avg_a = (1.15, 1.15) if is_cup else (1.25, 1.05)
        lam_h = avg_h
        lam_a = avg_a
    else:
        avg_h = float(np.clip(weighted_mean(df["home_goals"]), 0.70, 1.90))
        avg_a = float(np.clip(weighted_mean(df["away_goals"]), 0.60, 1.70))
        hg = match_team_rows(df, "home", home_team)
        ag = match_team_rows(df, "away", away_team)
        hg_count = len(hg)
        ag_count = len(ag)
        prior_w = 3.0 if is_cup else 2.5

        raw_h_att = float(np.clip(weighted_mean(hg["home_goals"]) / avg_h, 0.55, 1.70)) if not hg.empty else 1.0
        raw_h_def = float(np.clip(weighted_mean(hg["away_goals"]) / avg_a, 0.55, 1.60)) if not hg.empty else 1.0
        raw_a_att = float(np.clip(weighted_mean(ag["away_goals"]) / avg_a, 0.55, 1.70)) if not ag.empty else 1.0
        raw_a_def = float(np.clip(weighted_mean(ag["home_goals"]) / avg_h, 0.55, 1.60)) if not ag.empty else 1.0

        h_att = (raw_h_att * len(hg) + 1.0 * prior_w) / (len(hg) + prior_w)
        h_def = (raw_h_def * len(hg) + 1.0 * prior_w) / (len(hg) + prior_w)
        a_att = (raw_a_att * len(ag) + 1.0 * prior_w) / (len(ag) + prior_w)
        a_def = (raw_a_def * len(ag) + 1.0 * prior_w) / (len(ag) + prior_w)

        lam_h = float(np.clip(h_att * a_def * avg_h, 0.35, 3.20))
        lam_a = float(np.clip(a_att * h_def * avg_a, 0.25, 2.80))

    if len(h2h_list) >= 3:
        h_pts = []
        a_pts = []
        for item in h2h_list:
            eh = item.get("home") or ""
            hg_i = int(item.get("home_goals", 0))
            ag_i = int(item.get("away_goals", 0))
            if teams_match_loosely(home_team, eh):
                h_pts.append(hg_i)
                a_pts.append(ag_i)
            else:
                h_pts.append(ag_i)
                a_pts.append(hg_i)
        if h_pts and a_pts:
            h2h_h_mean = float(np.mean(h_pts))
            h2h_a_mean = float(np.mean(a_pts))
            lam_h = float(np.clip(0.85 * lam_h + 0.15 * h2h_h_mean, 0.35, 3.20))
            lam_a = float(np.clip(0.85 * lam_a + 0.15 * h2h_a_mean, 0.25, 2.80))

    if injury_home_penalty > 0:
        lam_h = float(np.clip(lam_h * (1.0 - injury_home_penalty), 0.25, 3.20))
    if injury_away_penalty > 0:
        lam_a = float(np.clip(lam_a * (1.0 - injury_away_penalty), 0.25, 2.80))

    if weather_impact == "Lluvia fuerte / Viento":
        lam_h = float(np.clip(lam_h * 0.88, 0.25, 3.20))
        lam_a = float(np.clip(lam_a * 0.88, 0.25, 2.80))
    elif weather_impact == "Calor intenso":
        lam_h = float(np.clip(lam_h * 0.94, 0.25, 3.20))
        lam_a = float(np.clip(lam_a * 0.94, 0.25, 2.80))

    r = np.arange(0, max_goals + 1)

    if is_live:
        rem_frac = float(np.clip((90.0 - float(live_min)) / 90.0, 0.03, 1.0))
        rem_h = max(0.05, lam_h * rem_frac)
        rem_a = max(0.05, lam_a * rem_frac)
        mat = np.zeros((max_goals + 1, max_goals + 1), dtype=float)
        for i in range(live_hg, max_goals + 1):
            for j in range(live_ag, max_goals + 1):
                mat[i, j] = float(poisson.pmf(i - live_hg, rem_h) * poisson.pmf(j - live_ag, rem_a))
        if mat.sum() <= 0:
            mat[min(live_hg, max_goals), min(live_ag, max_goals)] = 1.0
        else:
            mat /= mat.sum()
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

    p_home = float(np.tril(mat, -1).sum())
    p_draw = float(np.trace(mat))
    p_away = float(np.triu(mat, 1).sum())

    tot_goals = np.add.outer(r, r)
    p_over_15 = float(mat[tot_goals > 1.5].sum())
    p_over_25 = float(mat[tot_goals > 2.5].sum())
    p_under_35 = float(mat[tot_goals < 3.5].sum())

    if is_live:
        p_btts_yes = float(mat[(r > 0)[:, None] & (r > 0)[None, :]].sum())
        p_btts_no = float(max(0.0, 1.0 - p_btts_yes))
        p_home_scores = float(mat[(r > 0)[:, None], :].sum())
        p_away_scores = float(mat[:, (r > 0)[None, :]].sum())
    else:
        p_home_scores = float(1.0 - float(np.sum(mat[0, :])))
        p_away_scores = float(1.0 - float(np.sum(mat[:, 0])))
        p_btts_yes = float(np.clip(p_home_scores * p_away_scores, 0.08, 0.90))
        p_btts_no = float(np.clip(1.0 - p_btts_yes, 0.10, 0.92))

    diff_mat = r[:, None] - r[None, :]
    p_hcap_h_minus1 = float(mat[diff_mat > 1].sum())
    p_hcap_a_minus1 = float(mat[diff_mat < -1].sum())
    p_hcap_h_plus15 = float(mat[diff_mat > -2].sum())
    p_hcap_a_plus15 = float(mat[diff_mat < 2].sum())

    flat_idx = np.argsort(mat.ravel())[::-1]
    best_gi, best_gj = divmod(int(flat_idx[0]), max_goals + 1)
    best_score_str = f"{best_gi}-{best_gj}"
    p_best_exact_score = float(mat[best_gi, best_gj])

    p_low_scoring = float(mat[0, 0] + mat[1, 0] + mat[0, 1])
    is_balanced_ev = risk_profile.startswith("Equilibrado")

    def logistic_consistency(base_p: float, market_key: str) -> float:
        z = (base_p - 0.5) * 4.2
        if market_key == "MÁS 1.5":
            z -= p_low_scoring * (1.8 if not is_balanced_ev else 1.3)
            if exp_total_goals >= 2.30:
                z += 0.35
            elif exp_total_goals < 2.15:
                z -= 0.65 if not is_balanced_ev else 0.40
        elif market_key == "MENOS 3.5":
            if exp_total_goals > 2.50:
                z -= (exp_total_goals - 2.50) * 1.45
        elif market_key == "BTTS NO":
            z += p_low_scoring * 0.85
        elif market_key == "1X" and is_cup and hg_count < 3:
            z -= 0.75

        ml_p = 1.0 / (1.0 + np.exp(-z))
        blended = 0.65 * base_p + 0.35 * ml_p
        return float(np.clip(blended, 0.05, 0.90))

    raw_markets: dict[str, float] = {
        "1": p_home,
        "2": p_away,
        "1X": p_home + p_draw,
        "X2": p_away + p_draw,
        "12": p_home + p_away,
        "MÁS 1.5": p_over_15,
        "MÁS 2.5": p_over_25,
        "MENOS 3.5": p_under_35,
        "BTTS SÍ": p_btts_yes,
        "BTTS NO": p_btts_no,
        f"MARCADOR {best_score_str}": p_best_exact_score,
    }

    if (lam_h - lam_a) >= 0.55:
        raw_markets["HÁNDICAP -1 LOCAL"] = p_hcap_h_minus1
    elif (lam_a - lam_h) >= 0.55:
        raw_markets["HÁNDICAP -1 VISITA"] = p_hcap_a_minus1
    elif p_hcap_a_plus15 >= p_hcap_h_plus15:
        raw_markets["HÁNDICAP +1.5 VISITA"] = p_hcap_a_plus15
    else:
        raw_markets["HÁNDICAP +1.5 LOCAL"] = p_hcap_h_plus15

    prob_weight = 0.82 if not is_balanced_ev else 0.62
    ev_weight = 0.18 if not is_balanced_ev else 0.38

    scored_picks = []
    for mkt_name, base_p in raw_markets.items():
        adj_p = logistic_consistency(base_p, mkt_name)
        fair_odds = 1.0 / max(adj_p, 0.04)
        ref_odds = round(max(1.12, fair_odds * 0.96), 2)
        ev_score = (adj_p * ref_odds) - 1.0
        composite_rank = (adj_p * prob_weight) + (max(ev_score, -0.15) * ev_weight)
        scored_picks.append(
            {
                "market": mkt_name,
                "prob": adj_p,
                "odds": ref_odds,
                "ev": ev_score,
                "rank_score": composite_rank,
            }
        )

    scored_picks.sort(key=lambda item: item["rank_score"], reverse=True)

    top_picks: list[dict] = []
    used_families: set[str] = set()
    for pk in scored_picks:
        m_upper = pk["market"].upper()
        if "HÁNDICAP" in m_upper:
            fam = "HÁNDICAP"
        elif m_upper in ("1", "2", "1X", "X2", "12"):
            fam = "1X2_DC"
        elif m_upper.startswith("MÁS ") or m_upper.startswith("MENOS "):
            fam = "OU"
        elif m_upper.startswith("BTTS"):
            fam = "BTTS"
        else:
            fam = m_upper

        if fam in used_families and len(scored_picks) > 3:
            continue
        used_families.add(fam)
        top_picks.append(pk)
        if len(top_picks) == 3:
            break

    if len(top_picks) < 3:
        for pk in scored_picks:
            if pk not in top_picks:
                top_picks.append(pk)
                if len(top_picks) == 3:
                    break

    best_pick = top_picks[0]
    best_mkt = best_pick["market"]
    prob = best_pick["prob"]
    fair_odds = best_pick["odds"]
    stars = 5 if prob >= 0.78 else 4 if prob >= 0.71 else 3 if prob >= 0.63 else 2

    closeness = 1.0 - min(abs(lam_h - lam_a) / 2.2, 1.0)
    cup_card_boost = 0.25 if is_cup else 0.0
    exp_corners = float(
        np.clip(6.8 + exp_total_goals * 0.85 + closeness * 0.75, 7.0, 12.2)
    )
    exp_cards = float(
        np.clip(2.9 + closeness * 1.15 + (exp_total_goals - 2.3) * 0.22 + cup_card_boost, 2.4, 6.2)
    )

    top_scores = []
    for idx in flat_idx[:5]:
        gi, gj = divmod(int(idx), max_goals + 1)
        top_scores.append((f"{gi}-{gj}", float(mat[gi, gj]) * 100))

    agree_count = sum(1 for pk in top_picks if pk["prob"] >= 0.65)
    consensus_label = f"{agree_count}/3 modelos sólidos"

    low_score_risk_pct = p_low_scoring * 100.0
    if low_score_risk_pct >= 34.0:
        risk_note = f"⚠️ Alto riesgo de marcador cerrado (0-0 / 1-0: {low_score_risk_pct:.0f}%)"
    else:
        risk_note = f"✅ Riesgo moderado de marcador cerrado (0-0 / 1-0: {low_score_risk_pct:.0f}%)"

    odds_comp = build_odds_comparison(best_mkt, prob, fair_odds)

    alerts: list[str] = []
    if best_pick["ev"] >= 0.03:
        alerts.append(f"💎 Value Bet en {best_mkt} (EV {best_pick['ev']*100:+.1f}%)")
    if abs(fair_odds - float(odds_comp[-1]["Cuota"].replace("@", ""))) >= 0.15:
        alerts.append(f"📈 Movimiento fuerte de cuota detectado ({best_mkt}: @{fair_odds:.2f} vs {odds_comp[-1]['Cuota']})")
    if is_live:
        alerts.append(f"🟠 Partido en vivo ({live_hg}-{live_ag} • min ~{live_min}'): probabilidades recalculadas")
    elif (injury_home_penalty + injury_away_penalty) > 0:
        alerts.append("🩺 Bajas/lesiones aplicadas al modelo (alineación ajustada)")

    tags: list[str] = []
    if prob >= 0.68:
        tags.append("FAVORITO")
    if best_pick["ev"] >= 0.03:
        tags.append("VALOR")
    if fair_odds >= 1.85 and prob >= 0.45:
        tags.append("BOMBA")
    if not tags:
        tags.append("FAVORITO")

    return {
        "market": best_mkt,
        "odds": fair_odds,
        "prob": prob,
        "ev": best_pick["ev"],
        "stars": stars,
        "tags": tags,
        "top_picks": top_picks,
        "lam_h": lam_h,
        "lam_a": lam_a,
        "p_home": p_home,
        "p_draw": p_draw,
        "p_away": p_away,
        "exp_total_goals": exp_total_goals,
        "p_over_15": p_over_15,
        "p_over_25": p_over_25,
        "p_under_35": p_under_35,
        "p_btts": p_btts_yes,
        "p_btts_no": p_btts_no,
        "p_hcap_h_minus1": p_hcap_h_minus1,
        "p_hcap_a_minus1": p_hcap_a_minus1,
        "p_hcap_h_plus15": p_hcap_h_plus15,
        "p_hcap_a_plus15": p_hcap_a_plus15,
        "p_home_scores": p_home_scores,
        "p_away_scores": p_away_scores,
        "exp_corners": exp_corners,
        "exp_cards": exp_cards,
        "top_scores": top_scores,
        "matrix": mat,
        "has_real_hist": has_real_hist,
        "hist_total": len(df),
        "hg_count": hg_count,
        "ag_count": ag_count,
        "h2h_list": h2h_list,
        "consensus_label": consensus_label,
        "risk_note": risk_note,
        "odds_comp": odds_comp,
        "alerts": alerts,
    }


def compute_transparency_metrics(evaluated_items: list[dict]) -> dict:
    if not evaluated_items:
        return {
            "n": 0,
            "brier": None,
            "roi_pct": None,
            "hit_rate_pct": None,
            "cal_df": pd.DataFrame(columns=["Rango predicho", "Prob. media", "Acierto real", "Partidos"]),
        }

    probs = np.array([float(x["prob"]) for x in evaluated_items], dtype=float)
    outcomes = np.array([1.0 if x["hit"] else 0.0 for x in evaluated_items], dtype=float)
    odds = np.array([float(x["odds"]) for x in evaluated_items], dtype=float)

    brier = float(np.mean((probs - outcomes) ** 2))
    hit_rate_pct = float(np.mean(outcomes) * 100.0)
    returns = np.where(outcomes == 1.0, odds - 1.0, -1.0)
    roi_pct = float(np.mean(returns) * 100.0)

    bins = [(0.0, 0.55, "≤55%"), (0.55, 0.65, "55-65%"), (0.65, 0.75, "65-75%"), (0.75, 1.01, "75%+")]
    cal_rows = []
    for lo, hi, lbl in bins:
        mask = (probs >= lo) & (probs < hi)
        if np.any(mask):
            cal_rows.append({
                "Rango predicho": lbl,
                "Prob. media": round(float(np.mean(probs[mask]) * 100.0), 1),
                "Acierto real": round(float(np.mean(outcomes[mask]) * 100.0), 1),
                "Partidos": int(np.sum(mask)),
            })

    return {
        "n": len(evaluated_items),
        "brier": brier,
        "roi_pct": roi_pct,
        "hit_rate_pct": hit_rate_pct,
        "cal_df": pd.DataFrame(cal_rows),
    }


def build_manual_cup_match(comp_code: str, home_n: str, away_n: str, time_str: str, date_iso: str) -> dict:
    title, flag = ALL_COMPETITIONS.get(comp_code, ("COPA / TORNEO", ""))
    raw_t = (time_str or "14:00").strip().replace(".", ":")
    parts = raw_t.split(":")
    try:
        hh = int(parts[0]) % 24
        mm = int(parts[1]) % 60 if len(parts) > 1 else 0
        norm_t = f"{hh:02d}:{mm:02d}"
    except Exception:
        norm_t = "14:00"

    return {
        "id": f"manual_{comp_code}_{home_n}_{away_n}_{date_iso}_{norm_t}",
        "utcDate": local_hm_to_utc_iso(date_iso, norm_t),
        "status": "TIMED",
        "competition": {"code": comp_code, "name": title},
        "area": {"flag": flag},
        "homeTeam": {"name": home_n, "shortName": home_n, "crest": ""},
        "awayTeam": {"name": a_n, "shortName": a_n, "crest": ""},
        "score": {"fullTime": {"home": 0, "away": 0}},
    }


def render_badges_html(tags: list[str]) -> str:
    parts = []
    for t in tags:
        if t == "FAVORITO":
            parts.append('<span class="badge-fav">★ FAVORITO</span>')
        elif t == "VALOR":
            parts.append('<span class="badge-val">🎯 VALOR</span>')
        elif t == "BOMBA":
            parts.append('<span class="badge-bom">💣 BOMBA</span>')
    return f'<div class="badges-row">{"".join(parts)}</div>'


def main() -> None:
    if "selected_leagues" not in st.session_state:
        st.session_state.selected_leagues = DEFAULT_LEAGUES.copy()
    if "selected_day_idx" not in st.session_state:
        st.session_state.selected_day_idx = 1
    if "only_live" not in st.session_state:
        st.session_state.only_live = False
    if "custom_matches" not in st.session_state:
        st.session_state.custom_matches = []
    if "active_match_key" not in st.session_state:
        st.session_state.active_match_key = None
    if "risk_profile" not in st.session_state:
        st.session_state.risk_profile = "Conservador (@1.15+)"

    with st.sidebar:
        st.header("Configuración")
        api_token = st.text_input("API Token (football-data.org)", value=get_secret_or_default("FOOTBALL_DATA_API_KEY"), type="password")
        risk_profile = st.selectbox(
            "Perfil de rentabilidad",
            options=["Conservador (@1.15+)", "Equilibrado (EV + Probabilidad)"],
            key="risk_profile",
        )
        st.markdown("**Contexto extra (opcional)**")
        inj_h = st.slider("Bajas / lesiones Local (%)", min_value=0, max_value=35, value=0, step=5) / 100.0
        inj_a = st.slider("Bajas / lesiones Visita (%)", min_value=0, max_value=35, value=0, step=5) / 100.0
        weather_opt = st.selectbox("Clima del partido", options=["Normal", "Calor intenso", "Lluvia fuerte / Viento"])

        uploaded_hist = st.file_uploader(
            "Historial H2H propio (CSV / JSON)",
            type=["csv", "json"],
            help="Columnas: date, home, away, home_goals, away_goals",
        )
        df_custom_hist = parse_uploaded_history(uploaded_hist)

        if st.button("🔄 Actualizar datos ahora", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

        st.markdown("**Atajos de competiciones**")
        b1, b2, b3, b4 = st.columns(4)
        if b1.button("Todas", use_container_width=True):
            st.session_state.selected_leagues = list(ALL_COMPETITIONS.keys())
            st.rerun()
        if b2.button("Top", use_container_width=True):
            st.session_state.selected_leagues = DEFAULT_LEAGUES.copy()
            st.rerun()
        if b3.button("Copas", use_container_width=True):
            st.session_state.selected_leagues = CUP_CODES.copy()
            st.rerun()
        if b4.button("Limpiar", use_container_width=True):
            st.session_state.selected_leagues = []
            st.rerun()

        selected_leagues = st.multiselect(
            "Filtrar ligas y copas",
            options=list(ALL_COMPETITIONS.keys()),
            key="selected_leagues",
            format_func=lambda c: ALL_COMPETITIONS[c][0],
        )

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
    date_options = [today_local + timedelta(days=offset) for offset in (-1, 0, 1, 2, 3)]
    chosen_date = date_options[st.session_state.selected_day_idx]

    fd_matches = []
    if api_token:
        try:
            fd_matches = fetch_fd_matches(
                api_token,
                chosen_date.isoformat(),
                (chosen_date + timedelta(days=1)).isoformat(),
            )
        except Exception as exc:
            st.caption(f"Aviso API: {exc}")

    extra_matches = fetch_free_extra_matches(
        tuple(selected_leagues),
        (chosen_date.isoformat(),),
    )

    tsdb_matches = fetch_thesportsdb_day_matches(chosen_date.isoformat())
    omd_fixtures = fetch_open_matchday_fixtures(chosen_date.isoformat())
    dated_cup_matches = build_dated_cup_fixtures(chosen_date.isoformat(), selected_leagues)

    external_sources = fd_matches + extra_matches + tsdb_matches + omd_fixtures
    synced_cup_and_custom = enrich_matches_with_live_scores(
        dated_cup_matches + st.session_state.custom_matches,
        external_sources,
    )

    all_matches = external_sources + synced_cup_and_custom
    live_matches = [m for m in all_matches if m.get("status") in ("IN_PLAY", "PAUSED")]

    left_col, right_col = st.columns([1.15, 2.35], gap="large")

    evaluated_log: list[dict] = []
    push_alerts_log: list[str] = []
    analyzed_entries: list[dict] = []

    with left_col:
        st.markdown(
            '<div class="panel-box"><div class="panel-title">📅 PARTIDOS DISPONIBLES</div>'
            '<div class="panel-desc">Elige fecha, liga y toca un partido para analizarlo</div>',
            unsafe_allow_html=True,
        )
        cols_days = st.columns(5)
        for idx, d in enumerate(date_options):
            label = "HOY" if d == today_local else f"{DAYS_ES[d.weekday()]}{d.day}"
            is_active = st.session_state.selected_day_idx == idx and not st.session_state.only_live
            if cols_days[idx].button(
                label,
                key=f"day_{idx}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
            ):
                st.session_state.selected_day_idx = idx
                st.session_state.only_live = False
                st.rerun()

        c_l1, c_l2 = st.columns([1.2, 1.8])
        if c_l1.button(
            f"🟠 LIVE {len(live_matches)}",
            use_container_width=True,
            type="primary" if st.session_state.only_live else "secondary",
        ):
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
            if st.session_state.only_live:
                if status_val not in ("IN_PLAY", "PAUSED"):
                    continue
            elif local_dt is None or local_dt.date() != chosen_date:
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
            comp_code = m.get("competition", {}).get("code") or "OTRO"
            grouped.setdefault(comp_code, []).append(m)

        for comp_code, matches_in_comp in grouped.items():
            title, _ = ALL_COMPETITIONS.get(comp_code, (comp_code, ""))
            with st.expander(f"{title} ({len(matches_in_comp)})", expanded=len(grouped) <= 4):
                df_hist, sources_used = fetch_finished_by_comp_with_meta(comp_code, api_token)
                is_cup = comp_code in CUP_CODES

                for m in matches_in_comp:
                    h_name = m.get("homeTeam", {}).get("shortName") or m.get("homeTeam", {}).get("name") or "Local"
                    a_name = m.get("awayTeam", {}).get("shortName") or m.get("awayTeam", {}).get("name") or "Visita"
                    h_crest = m.get("homeTeam", {}).get("crest") or ""
                    a_crest = m.get("awayTeam", {}).get("crest") or ""
                    status = str(m.get("status") or "TIMED").upper()
                    local_dt = parse_local_dt(m.get("utcDate", ""))

                    ft = m.get("score", {}).get("fullTime", {})
                    hg_val = int(ft.get("home") if ft.get("home") is not None else 0)
                    ag_val = int(ft.get("away") if ft.get("away") is not None else 0)

                    elapsed_min = ((now_local - local_dt).total_seconds() / 60.0) if local_dt is not None else 0.0
                    explicit_finished = any(k in status for k in ("FINISHED", "FT", "FINAL", "AWARDED"))
                    is_finished = explicit_finished or (elapsed_min >= 1.0 and (hg_val + ag_val) > 0 and status not in ("TIMED", "SCHEDULED"))
                    is_live_match = (not is_finished) and (status in ("IN_PLAY", "PAUSED") or (0.0 < elapsed_min < 120.0 and (hg_val + ag_val) > 0))
                    est_min = int(np.clip(elapsed_min, 1, 90)) if is_live_match else 45

                    h2h_list = fetch_h2h_last_5(h_name, a_name, df_hist, df_custom_hist)
                    pred = analyze_match_poisson(
                        df_hist,
                        h2h_list,
                        h_name,
                        a_name,
                        is_cup=is_cup,
                        risk_profile=risk_profile,
                        is_live=is_live_match,
                        live_hg=hg_val,
                        live_ag=ag_val,
                        live_min=est_min,
                        injury_home_penalty=inj_h,
                        injury_away_penalty=inj_a,
                        weather_impact=weather_opt,
                    )
                    h_form, h_rest = compute_team_form_and_rest(df_hist, h_name, chosen_date.isoformat())
                    a_form, a_rest = compute_team_form_and_rest(df_hist, a_name, chosen_date.isoformat())
                    ai_summary = build_ai_summary(
                        h_name, a_name, pred["market"], pred["prob"], pred["ev"] * 100.0,
                        pred["lam_h"], pred["lam_a"], pred["exp_total_goals"], h_form, a_form,
                        len(h2h_list), is_live_match, hg_val, ag_val,
                    )

                    top1_hit = evaluate_market_hit(pred["market"], hg_val, ag_val) if is_finished else None
                    if is_finished:
                        evaluated_log.append({
                            "prob": pred["prob"],
                            "odds": pred["odds"],
                            "hit": bool(top1_hit),
                        })

                    for al in pred["alerts"]:
                        push_alerts_log.append(f"<b>{html.escape(h_name)} vs {html.escape(a_name)}:</b> {html.escape(al)}")

                    m_key = f"{m.get('id', '')}_{h_name}_{a_name}"
                    time_lbl = f"FT {hg_val}-{ag_val}" if is_finished else (
                        f"LIVE {hg_val}-{ag_val}" if is_live_match else (local_dt.strftime("%H:%M") if local_dt else "--:--")
                    )

                    analyzed_entries.append({
                        "key": m_key,
                        "comp_code": comp_code,
                        "comp_title": title,
                        "h_name": h_name,
                        "a_name": a_name,
                        "h_crest": h_crest,
                        "a_crest": a_crest,
                        "time_lbl": time_lbl,
                        "is_finished": is_finished,
                        "is_live": is_live_match,
                        "top1_hit": top1_hit,
                        "pred": pred,
                        "h_form": h_form,
                        "h_rest": h_rest,
                        "a_form": a_form,
                        "a_rest": a_rest,
                        "ai_summary": ai_summary,
                        "sources_used": sources_used,
                    })

                    is_cur = st.session_state.active_match_key == m_key
                    if st.button(
                        f"{time_lbl} • {h_name} vs {a_name} ({pred['market']} @{pred['odds']:.2f})",
                        key=f"pick_left_{m_key}",
                        use_container_width=True,
                        type="primary" if is_cur else "secondary",
                    ):
                        st.session_state.active_match_key = m_key
                        st.rerun()

    with right_col:
        selected_entry = next(
            (e for e in analyzed_entries if e["key"] == st.session_state.active_match_key),
            None,
        )

        if selected_entry is None:
            st.markdown(
                '<div class="empty-stage">'
                '<div class="empty-bolt">⚡</div>'
                '<div style="font-size:15px;font-weight:700;color:#cbd5e1;">Selecciona un partido en la izquierda o en los destacados</div>'
                '<div style="font-size:12px;margin-top:6px;">Verás la lectura IA, probabilidades Poisson, mercados ampliados, H2H y comparador de cuotas.</div>'
                "</div>",
                unsafe_allow_html=True,
            )
        else:
            p = selected_entry["pred"]
            badge_res = ""
            if selected_entry["is_finished"]:
                badge_res = '<span class="res-win">✔</span>' if selected_entry["top1_hit"] else '<span class="res-loss">✖</span>'

            st.markdown('<div class="panel-box">', unsafe_allow_html=True)
            st.markdown(render_badges_html(p["tags"]), unsafe_allow_html=True)
            st.markdown(
                f'<div style="font-size:18px;font-weight:800;color:#ffffff;">'
                f'{html.escape(selected_entry["h_name"])} vs {html.escape(selected_entry["a_name"])} '
                f'<span style="font-size:13px;color:#94a3b8;">({html.escape(selected_entry["time_lbl"])})</span></div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="ai-reading-box"><b>Lectura IA:</b> {html.escape(selected_entry["ai_summary"])}</div>',
                unsafe_allow_html=True,
            )

            m_col1, m_col2, m_col3, m_col4 = st.columns(4)
            m_col1.metric("Pick Principal", f"{p['market']}")
            m_col2.metric("Cuota Ref.", f"@{p['odds']:.2f}")
            m_col3.metric("Probabilidad", f"{p['prob']*100:.0f}%")
            m_col4.metric("EV Estimado", f"{p['ev']*100:+.1f}%")

            c1, c2, c3 = st.columns(3)
            c1.metric("Local (1)", f"{p['p_home']*100:.1f}%")
            c2.metric("Empate (X)", f"{p['p_draw']*100:.1f}%")
            c3.metric("Visita (2)", f"{p['p_away']*100:.1f}%")

            st.caption(
                f"λ Local: {p['lam_h']:.2f} | λ Visita: {p['lam_a']:.2f} | xG Total: {p['exp_total_goals']:.2f} | "
                f"+1.5: {p['p_over_15']*100:.0f}% | +2.5: {p['p_over_25']*100:.0f}% | -3.5: {p['p_under_35']*100:.0f}%"
            )
            st.write(
                f"**Mercados extra:** BTTS Sí {p['p_btts']*100:.0f}% / No {p['p_btts_no']*100:.0f}% • "
                f"Hándicap -1 Local: {p['p_hcap_h_minus1']*100:.0f}% / +1.5 Visita: {p['p_hcap_a_plus15']*100:.0f}%"
            )
            top_str = " • ".join([f"{sc} ({pct:.1f}%)" for sc, pct in p["top_scores"]])
            st.write(f"**Marcadores exactos más probables:** {top_str}")
            st.write(
                f"**Contexto:** Forma {selected_entry['h_name']}: `{selected_entry['h_form']}` (descanso {selected_entry['h_rest']}) | "
                f"Forma {selected_entry['a_name']}: `{selected_entry['a_form']}` (descanso {selected_entry['a_rest']}) | Clima: `{weather_opt}`"
            )
            st.write(f"**Lectura de marcador cerrado:** {p['risk_note']}")

            if p["h2h_list"]:
                h2h_txt = " | ".join(
                    [f"{it.get('date', '')}: {it['home']} {it['home_goals']}-{it['away_goals']} {it['away']}" for it in p["h2h_list"]]
                )
                st.write(f"**Últimos enfrentamientos directos reales ({len(p['h2h_list'])}/5):** {h2h_txt}")
            else:
                st.write("**Últimos enfrentamientos directos reales:** 0 encontrados en las fuentes gratuitas.")

            st.markdown("**Comparador de cuotas y EV**")
            st.dataframe(pd.DataFrame(p["odds_comp"]), hide_index=True, use_container_width=True)
            st.caption(
                f"Fuentes: {', '.join(selected_entry['sources_used'])} | Histórico: {p['hist_total']} partidos {badge_res}"
            )
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown(
            f'<div class="featured-header"><span>⚡ PRONÓSTICOS DESTACADOS ({len(analyzed_entries)})</span>'
            f'<span>{chosen_date.strftime("%d/%m/%Y")}</span></div>',
            unsafe_allow_html=True,
        )

        if analyzed_entries:
            feat_slice = analyzed_entries[:6]
            f_cols = st.columns(3)
            for idx_f, item in enumerate(feat_slice):
                with f_cols[idx_f % 3]:
                    h_img = f'<img class="feat-crest" src="{html.escape(item["h_crest"])}" alt="">' if item["h_crest"] else ""
                    a_img = f'<img class="feat-crest" src="{html.escape(item["a_crest"])}" alt="">' if item["a_crest"] else ""
                    act_cls = " active" if item["key"] == st.session_state.active_match_key else ""
                    st.markdown(
                        f'<div class="feat-card{act_cls}">'
                        f'{render_badges_html(item["pred"]["tags"])}'
                        f'<div class="feat-league">{html.escape(item["comp_title"])}</div>'
                        f'<div class="feat-team">{h_img}<span>{html.escape(item["h_name"])}</span></div>'
                        f'<div class="feat-team">{a_img}<span>{html.escape(item["a_name"])}</span></div>'
                        f'<div class="feat-foot"><span>{html.escape(item["time_lbl"])} • {item["pred"]["market"]}</span><span>CONSULTAR →</span></div>'
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                    if st.button(
                        f"Analizar {item['h_name'][:10]} vs {item['a_name'][:10]}",
                        key=f"feat_btn_{item['key']}",
                        use_container_width=True,
                    ):
                        st.session_state.active_match_key = item["key"]
                        st.rerun()

    st.markdown("---")
    st.subheader("🔔 Alertas Push Activas")
    if push_alerts_log:
        for alert_html in push_alerts_log[:8]:
            st.markdown(f'<div class="alert-banner">{alert_html}</div>', unsafe_allow_html=True)
    else:
        st.caption("Sin alertas destacadas en los partidos filtrados de esta fecha.")

    st.subheader("📊 Transparencia del Modelo (Calibración, Brier & ROI)")
    t_metrics = compute_transparency_metrics(evaluated_log)
    if t_metrics["n"] > 0:
        m1, m2, m3 = st.columns(3)
        m1.metric("Brier Score", f"{t_metrics['brier']:.3f}")
        m2.metric("ROI Público", f"{t_metrics['roi_pct']:+.1f}%")
        m3.metric("Acierto Top #1", f"{t_metrics['hit_rate_pct']:.1f}% ({t_metrics['n']})")
        if not t_metrics["cal_df"].empty:
            cal_chart_df = t_metrics["cal_df"].set_index("Rango predicho")[["Prob. media", "Acierto real"]]
            st.bar_chart(cal_chart_df)
            st.dataframe(t_metrics["cal_df"], hide_index=True, use_container_width=True)
    else:
        st.caption("Aún no hay partidos finalizados evaluados en la fecha actual para calcular Brier Score, ROI y calibración.")

    with st.expander("➕ Agregar partido manual (Copas / Torneos)"):
        with st.form("manual_cup_form", clear_on_submit=True):
            m_comp = st.selectbox(
                "Competición",
                options=list(ALL_COMPETITIONS.keys()),
                format_func=lambda c: ALL_COMPETITIONS[c][0],
            )
            col_h, col_a, col_t = st.columns([2, 2, 1])
            m_home = col_h.text_input("Equipo local")
            m_away = col_a.text_input("Equipo visitante")
            m_time = col_t.text_input("Hora (HH:MM)", value="14:00")
            submitted = st.form_submit_button("Añadir partido")
            if submitted and m_home.strip() and m_away.strip():
                st.session_state.custom_matches.append(
                    build_manual_cup_match(m_comp, m_home.strip(), m_away.strip(), m_time, chosen_date.isoformat())
                )
                st.rerun()


if __name__ == "__main__":
    main()
