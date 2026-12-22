from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import html
import io
import json
import time
import unicodedata
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from scipy.stats import poisson
import streamlit as st

st.set_page_config(
    page_title="BULLET.io — Análisis Integral (1X2, H2H, Hándicap, Goles, Córners, Tarjetas)",
    page_icon="⚡",
    layout="wide",
)

LOCAL_TZ = ZoneInfo("America/Tegucigalpa")

st.markdown(
    """
    <style>
    .stApp { background-color: #060b14; color: #f1f5f9; }
    header[data-testid="stHeader"] { background-color: #060b14; }
    section[data-testid="stSidebar"] { background-color: #0b1220; border-right: 1px solid #1a273b; }
    [data-testid="stFileUploaderDropzone"] {
        background-color: #0f1a2b !important;
        border: 1px dashed #2c4366 !important;
        color: #cbd5e1 !important;
    }
    [data-testid="stFileUploaderDropzone"] button {
        background-color: #162842 !important;
        color: #f8fafc !important;
        border: 1px solid #2e4b75 !important;
    }
    .top-brand-bar {
        display: flex; justify-content: space-between; align-items: center;
        padding: 10px 6px 14px 6px; border-bottom: 1px solid #162235;
        margin-bottom: 16px; gap: 12px; flex-wrap: wrap;
    }
    .brand-main { font-size: 28px; font-weight: 900; color: #16e088; letter-spacing: -0.5px; line-height: 1.05; }
    .brand-sub { font-size: 11px; font-weight: 700; letter-spacing: 0.8px; color: #cbd5e1; text-transform: uppercase; margin-top: 3px; }
    .brand-formula { font-size: 12px; color: #94a3b8; margin-top: 3px; }
    .brand-formula span { color: #16e088; font-weight: 700; }
    .right-status-pill {
        background: #0d241c; border: 1px solid #195c43; color: #34d399;
        font-size: 12px; font-weight: 700; padding: 8px 14px; border-radius: 10px;
    }
    .panel-box {
        background: #0c1422; border: 1px solid #1b293e;
        border-radius: 14px; padding: 16px; margin-bottom: 12px;
    }
    .panel-title { font-size: 14px; font-weight: 800; color: #f8fafc; margin-bottom: 2px; }
    .panel-desc { font-size: 12px; color: #8496b0; margin-bottom: 10px; }
    .empty-stage {
        background: #0b1320; border: 1px solid #1a283d; border-radius: 14px;
        min-height: 240px; display: flex; flex-direction: column;
        align-items: center; justify-content: center; text-align: center;
        padding: 28px 18px; color: #94a3b8;
    }
    .empty-bolt { font-size: 32px; color: #475569; margin-bottom: 10px; }
    .radiography-box {
        background: #0f1b2d; border: 1px solid #1f3352; border-radius: 12px;
        padding: 13px 16px; margin: 10px 0 12px 0; font-size: 14px; line-height: 1.55; color: #e2e8f0;
    }
    .odds-strip {
        display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 8px; margin: 10px 0 12px 0;
    }
    .odds-box {
        background: #0d1828; border: 1px solid #223552; border-radius: 10px; padding: 10px 12px;
    }
    .odds-box-lbl { font-size: 10px; font-weight: 800; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.5px; }
    .odds-box-val { font-size: 15px; font-weight: 900; color: #f8fafc; margin-top: 2px; }
    .odds-box-sub { font-size: 11px; color: #38bdf8; margin-top: 2px; }
    .vs-grid {
        display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 10px; margin: 10px 0 12px 0;
    }
    .vs-card {
        background: #0d1726; border: 1px solid #1f324d; border-radius: 12px; padding: 12px 14px;
    }
    .vs-card-title { font-size: 14px; font-weight: 900; color: #f8fafc; margin-bottom: 8px; display: flex; justify-content: space-between; align-items: center; }
    .vs-tag-l { background: #172d4d; color: #60a5fa; font-size: 10px; padding: 2px 7px; border-radius: 999px; }
    .vs-tag-v { background: #3b1d12; color: #fb923c; font-size: 10px; padding: 2px 7px; border-radius: 999px; }
    .vs-row { display: flex; justify-content: space-between; font-size: 12px; color: #94a3b8; padding: 4px 0; border-top: 1px solid #162336; }
    .vs-row strong { color: #f1f5f9; }
    .form-card { background: #0f1a2b; border: 1px solid #1d2f49; border-radius: 12px; padding: 12px 14px; margin-bottom: 12px; }
    .prob-bar { display: flex; width: 100%; height: 36px; border-radius: 10px; overflow: hidden; gap: 3px; margin: 8px 0 12px 0; }
    .prob-seg { display: flex; align-items: center; justify-content: center; font-weight: 800; font-size: 13px; color: #fff; }
    .val-card { background: #0f1a2b; border: 1px solid #1e314d; border-radius: 12px; padding: 12px 14px; height: 100%; }
    .val-card.best-val { border-color: #16e088; background: #0d221c; }
    .best-tag { display: inline-block; background: #16e088; color: #05110b; font-size: 10px; font-weight: 900; padding: 2px 8px; border-radius: 999px; margin-bottom: 6px; }
    .val-line { display: flex; justify-content: space-between; font-size: 12px; color: #94a3b8; margin-top: 6px; }
    .val-line strong { color: #f8fafc; font-size: 13px; }
    .ev-pill-pos { background: #0f3827; border: 1px solid #16a34a; color: #4ade80; font-weight: 800; padding: 2px 8px; border-radius: 8px; font-size: 12px; }
    .ev-pill-neg { background: #331420; border: 1px solid #9f1239; color: #fda4af; font-weight: 800; padding: 2px 8px; border-radius: 8px; font-size: 12px; }
    .ev-pill-na { background: #1e293b; border: 1px solid #475569; color: #cbd5e1; font-weight: 700; padding: 2px 8px; border-radius: 8px; font-size: 11px; }
    .dark-tbl-wrap { background: #0b1320; border: 1px solid #1e314d; border-radius: 12px; overflow-x: auto; margin: 6px 0 14px 0; }
    table.dark-tbl { width: 100%; border-collapse: collapse; font-size: 12px; color: #e2e8f0; }
    table.dark-tbl th { background: #101d32; color: #94a3b8; font-weight: 800; text-transform: uppercase; font-size: 10px; letter-spacing: 0.5px; padding: 9px 10px; border-bottom: 1px solid #1e314d; text-align: left; }
    table.dark-tbl td { padding: 8px 10px; border-bottom: 1px solid #152338; }
    table.dark-tbl tr:last-child td { border-bottom: none; }
    table.heat-tbl { width: 100%; border-collapse: collapse; font-size: 12px; text-align: center; }
    table.heat-tbl th { background: #101d32; color: #93c5fd; font-weight: 800; padding: 8px; border: 1px solid #1b2c46; font-size: 11px; }
    table.heat-tbl td { padding: 9px 8px; border: 1px solid #16253b; font-weight: 700; color: #f8fafc; }
    .pick-fav-box { background: linear-gradient(90deg, #102542 0%, #0d1d33 100%); border: 1px solid #2563eb; border-radius: 14px; padding: 14px 18px; margin-top: 12px; }
    .pick-fav-top { display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 10px; }
    .pick-fav-badge { background: #16a34a; color: #fff; font-size: 11px; font-weight: 900; padding: 4px 10px; border-radius: 8px; }
    .conf-badge { background: #1e3a8a; color: #bfdbfe; font-size: 11px; font-weight: 700; padding: 3px 9px; border-radius: 8px; margin-left: 6px; }
    .warn-badge { background: #451a03; border: 1px solid #f59e0b; color: #fde68a; font-size: 11px; font-weight: 700; padding: 3px 9px; border-radius: 8px; margin-left: 6px; }
    .odds-chip { background: #0b1322; border: 1px solid #334155; color: #f8fafc; font-weight: 800; padding: 5px 12px; border-radius: 9px; font-size: 13px; }
    .featured-header { display: flex; justify-content: space-between; align-items: center; margin: 14px 0 10px 2px; font-size: 12px; font-weight: 800; letter-spacing: 0.7px; color: #cbd5e1; text-transform: uppercase; }
    .feat-card { background: #0d1626; border: 1px solid #1c2c44; border-radius: 14px; padding: 12px 14px; margin-bottom: 8px; }
    .feat-card.active { border-color: #16e088; background: #0f1d24; }
    .badges-row { display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 8px; }
    .badge-fav { background: #132c1e; border: 1px solid #22c55e; color: #4ade80; font-size: 10px; font-weight: 800; padding: 2px 8px; border-radius: 999px; }
    .badge-val { background: #12243a; border: 1px solid #38bdf8; color: #7dd3fc; font-size: 10px; font-weight: 800; padding: 2px 8px; border-radius: 999px; }
    .badge-warn { background: #3b2408; border: 1px solid #f59e0b; color: #fcd34d; font-size: 10px; font-weight: 800; padding: 2px 8px; border-radius: 999px; }
    .feat-league { font-size: 10px; font-weight: 700; color: #7c8fa8; letter-spacing: 0.6px; text-transform: uppercase; margin-bottom: 6px; }
    .feat-team { display: flex; align-items: center; gap: 8px; font-size: 14px; font-weight: 700; color: #f8fafc; margin-bottom: 5px; }
    .feat-foot { display: flex; justify-content: space-between; align-items: center; font-size: 11px; color: #38bdf8; font-weight: 700; margin-top: 8px; padding-top: 6px; border-top: 1px solid #172438; }
    .alert-banner { background: #0d2219; border: 1px solid #166534; border-left: 4px solid #16e088; border-radius: 10px; padding: 9px 12px; margin-bottom: 8px; font-size: 12px; color: #dcfce7; }
    .h2h-row { display: flex; justify-content: space-between; font-size: 12px; padding: 5px 0; border-bottom: 1px solid #17263b; color: #cbd5e1; }
    div[data-testid="stButton"] > button[kind="secondary"] { background-color: #0e1726 !important; color: #cbd5e1 !important; border: 1px solid #1e2e47 !important; border-radius: 10px !important; font-weight: 700 !important; font-size: 12px !important; }
    div[data-testid="stButton"] > button[kind="primary"] { background-color: #16e088 !important; color: #05110b !important; border: 1px solid #4ade80 !important; border-radius: 10px !important; font-weight: 800 !important; font-size: 12px !important; }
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
}

CUP_META = {
    "UWCL": ("Champions League Fem.", "https://crests.football-data.org/CL.png", "PD", "uefa.w.champions_league", ["uefa.w.champions"]),
    "CDR": ("Copa del Rey", "https://crests.football-data.org/760.svg", "PD", "esp.copa_del_rey", []),
    "FAC": ("FA Cup", "https://crests.football-data.org/770.svg", "PL", "eng.fa", []),
    "EFL": ("Copa de la Liga Inglesa", "https://crests.football-data.org/770.svg", "PL", "eng.efl_cup", ["eng.league_cup"]),
    "DFB": ("DFB-Pokal", "https://crests.football-data.org/759.svg", "BL1", "ger.dfb_pokal", []),
    "CIT": ("Coppa Italia", "https://crests.football-data.org/784.svg", "SA", "ita.coppa_italia", []),
    "CDF": ("Coupe de France", "https://crests.football-data.org/773.svg", "FL1", "fra.coupe_de_france", []),
    "KNVB": ("Copa Países Bajos", "https://crests.football-data.org/8601.svg", "DED", "ned.knvb_beker", ["ned.dutch_cup"]),
    "TACA": ("Taça de Portugal", "https://crests.football-data.org/765.svg", "PPL", "por.taca_de_portugal", ["por.cup"]),
}

EXTRA_COMPETITIONS = {
    "TUR_CUP": ("Copa de Turquía", ""),
    "EFL_TROPHY": ("EFL Trophy", "https://crests.football-data.org/770.svg"),
    "ENG_L1": ("League One", "https://crests.football-data.org/770.svg"),
    "ITA_SUP": ("Supercoppa Italiana", "https://crests.football-data.org/784.svg"),
    "MX_W": ("Liga MX Femenil", ""),
    "OTRO": ("Otras competiciones", ""),
}

OPENFOOTBALL_MULTI_URLS: dict[str, list[str]] = {
    "PL": ["https://raw.githubusercontent.com/openfootball/football.json/master/2026-27/en.1.json", "https://raw.githubusercontent.com/openfootball/football.json/master/2025-26/en.1.json"],
    "PD": ["https://raw.githubusercontent.com/openfootball/football.json/master/2026-27/es.1.json", "https://raw.githubusercontent.com/openfootball/football.json/master/2025-26/es.1.json"],
    "SD": ["https://raw.githubusercontent.com/openfootball/football.json/master/2026-27/es.2.json", "https://raw.githubusercontent.com/openfootball/football.json/master/2025-26/es.2.json"],
    "BL1": ["https://raw.githubusercontent.com/openfootball/football.json/master/2026-27/de.1.json", "https://raw.githubusercontent.com/openfootball/football.json/master/2025-26/de.1.json"],
    "SA": ["https://raw.githubusercontent.com/openfootball/football.json/master/2026-27/it.1.json", "https://raw.githubusercontent.com/openfootball/football.json/master/2025-26/it.1.json"],
    "FL1": ["https://raw.githubusercontent.com/openfootball/football.json/master/2026-27/fr.1.json", "https://raw.githubusercontent.com/openfootball/football.json/master/2025-26/fr.1.json"],
}

OPEN_MATCHDAY_RESULTS_URL = "https://raw.githubusercontent.com/oladeeayo/open-matchday/main/data/results_2627.csv"
OPEN_MATCHDAY_FIXTURES_URL = "https://raw.githubusercontent.com/oladeeayo/open-matchday/main/data/fixtures_2627.csv"

ALL_COMPETITIONS = {**FD_COMPETITIONS, **{k: (v[0], v[1]) for k, v in CUP_META.items()}, **EXTRA_COMPETITIONS}
CUP_CODES = ["CL"] + list(CUP_META.keys()) + ["TUR_CUP", "EFL_TROPHY", "ITA_SUP"]
DEFAULT_LEAGUES = ["PL", "PD", "SD", "BL1", "SA", "FL1", "PPL", "CL", "TUR_CUP", "EFL_TROPHY", "ENG_L1", "ITA_SUP", "MX_W", "OTRO"] + list(CUP_META.keys())

FD_BASE_URL = "https://api.football-data.org/v4"
ESPN_BASE_URL = "https://site.api.espn.com/apis/site/v2/sports/soccer"
THESPORTSDB_FREE_URL = "https://www.thesportsdb.com/api/v1/json/123"


@dataclass(frozen=True)
class MatchRatings:
    lam_home: float
    lam_away: float
    obs_count: int
    confidence: float
    warning: str | None


def strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text or "")
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).lower().strip()


def canonical_team_key(name: str) -> str:
    s = strip_accents(name)
    for ch in ["-", "/", ".", ",", "'", "’", "(", ")"]:
        s = s.replace(ch, " ")
    tokens = s.split()
    s = " ".join(tokens)
    if "braga" in s:
        return "braga"
    if "viseu" in s or "academico" in s or "acad" in s:
        return "acad_viseu"
    if "estoril" in s:
        return "estoril"
    if "sporting" in s and ("lisboa" in s or "lisbon" in s or "portugal" in s or "cp" in tokens or s == "sporting"):
        return "sporting_lisboa"
    stop = {
        "fc", "cf", "fk", "sc", "cd", "ud", "ac", "as", "afc", "ssc", "gd",
        "club", "futbol", "football", "deportivo", "real", "atletico", "women",
        "u21", "the", "de", "del", "la", "las", "los",
    }
    toks = [w for w in tokens if w not in stop and len(w) >= 3]
    if toks:
        return "_".join(toks[:2])
    return "".join(ch for ch in s if ch.isalnum())[:8]


def match_pair_key(home_name: str, away_name: str, date_iso: str = "") -> str:
    kh, ka = canonical_team_key(home_name), canonical_team_key(away_name)
    pair = "__".join(sorted([kh, ka]))
    return f"{date_iso}__{pair}" if date_iso else pair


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


def teams_match_loosely(a: str, b: str) -> bool:
    ka, kb = canonical_team_key(a), canonical_team_key(b)
    if ka and kb and (ka == kb or ka in kb or kb in ka):
        return True
    sa, sb = strip_accents(a), strip_accents(b)
    return bool(sa and sb and (sa in sb or sb in sa))


def _infer_comp_code(league_raw: str, country_raw: str = "") -> str | None:
    lbl = strip_accents(f"{league_raw} {country_raw}")
    if "premier league" in lbl and "women" not in lbl: return "PL"
    if "la liga" in lbl or "laliga" in lbl or "primera division" in lbl: return "SD" if ("hypermotion" in lbl or "segunda" in lbl) else "PD"
    if "bundesliga" in lbl and "2" not in lbl: return "BL1"
    if "supercoppa" in lbl or ("super cup" in lbl and "italy" in lbl): return "ITA_SUP"
    if "serie a" in lbl: return "SA"
    if "ligue 1" in lbl: return "FL1"
    if "championship" in lbl and "england" in lbl: return "ELC"
    if "efl trophy" in lbl or "football league trophy" in lbl: return "EFL_TROPHY"
    if "league one" in lbl: return "ENG_L1"
    if "eredivisie" in lbl: return "DED"
    if "primeira liga" in lbl or "liga portugal" in lbl: return "PPL"
    if "brasileirao" in lbl: return "BSA"
    if "liga mx" in lbl and ("women" in lbl or "femenil" in lbl): return "MX_W"
    if "turkish cup" in lbl or "turkiye kupasi" in lbl: return "TUR_CUP"
    if "champions league" in lbl and ("women" in lbl or "uwcl" in lbl): return "UWCL"
    if "champions league" in lbl or "uefa champions" in lbl: return "CL"
    if "copa del rey" in lbl: return "CDR"
    if "fa cup" in lbl: return "FAC"
    if "efl" in lbl or "carabao" in lbl: return "EFL"
    if "dfb" in lbl or "pokal" in lbl: return "DFB"
    if "coppa italia" in lbl: return "CIT"
    if "coupe de france" in lbl: return "CDF"
    if "knvb" in lbl or "dutch cup" in lbl: return "KNVB"
    if "taca" in lbl: return "TACA"
    return None


def _normalize_history_df(df_in: pd.DataFrame) -> pd.DataFrame:
    if df_in is None or df_in.empty:
        return pd.DataFrame(columns=["date", "home", "away", "home_goals", "away_goals", "comp_code"])
    col_map = {}
    for c in df_in.columns:
        cl = str(c).strip().lower()
        if cl in ("date", "fecha", "match_date"): col_map[c] = "date"
        elif cl in ("home", "local", "hometeam", "home_team", "team1"): col_map[c] = "home"
        elif cl in ("away", "visita", "visitante", "awayteam", "away_team", "team2"): col_map[c] = "away"
        elif cl in ("home_goals", "goles_local", "hg", "ft_home", "fthg"): col_map[c] = "home_goals"
        elif cl in ("away_goals", "goles_visita", "ag", "ft_away", "ftag"): col_map[c] = "away_goals"
        elif cl in ("league", "competition", "comp", "tournament"): col_map[c] = "league_raw"
    df_n = df_in.rename(columns=col_map)
    if not {"home", "away", "home_goals", "away_goals"}.issubset(df_n.columns):
        return pd.DataFrame(columns=["date", "home", "away", "home_goals", "away_goals", "comp_code"])
    if "date" not in df_n.columns: df_n["date"] = ""
    df_n["comp_code"] = df_n["league_raw"].apply(lambda x: _infer_comp_code(str(x or "")) or "") if "league_raw" in df_n.columns else ""
    df_n["home_goals"] = pd.to_numeric(df_n["home_goals"], errors="coerce")
    df_n["away_goals"] = pd.to_numeric(df_n["away_goals"], errors="coerce")
    df_n = df_n.dropna(subset=["home", "away", "home_goals", "away_goals"])
    df_n["home_goals"], df_n["away_goals"] = df_n["home_goals"].astype(int), df_n["away_goals"].astype(int)
    return df_n[["date", "home", "away", "home_goals", "away_goals", "comp_code"]]


def parse_uploaded_odds(uploaded_file) -> dict[str, dict]:
    if uploaded_file is None: return {}
    try:
        raw = uploaded_file.getvalue()
        if (uploaded_file.name or "").lower().endswith(".json"):
            payload = json.loads(raw.decode("utf-8"))
            rows = payload.get("odds", payload) if isinstance(payload, dict) else payload
            df_o = pd.DataFrame(rows)
        else:
            df_o = pd.read_csv(io.BytesIO(raw))
        if df_o.empty: return {}
        out: dict[str, dict] = {}
        for _, r in df_o.iterrows():
            h = str(r.get("home") or r.get("local") or "").strip()
            a = str(r.get("away") or r.get("visita") or "").strip()
            if not h or not a: continue
            def f_or_none(keys):
                for k in keys:
                    if k in r and pd.notna(r[k]):
                        v = float(r[k])
                        if v > 1.0: return v
                return None
            rec = {
                "open_1": f_or_none(["open_1", "o1"]), "open_x": f_or_none(["open_x", "ox"]), "open_2": f_or_none(["open_2", "o2"]),
                "odds_1": f_or_none(["odds_1", "1", "cur_1"]), "odds_x": f_or_none(["odds_x", "x", "cur_x"]), "odds_2": f_or_none(["odds_2", "2", "cur_2"]),
                "close_1": f_or_none(["close_1", "c1"]), "close_x": f_or_none(["close_x", "cx"]), "close_2": f_or_none(["close_2", "c2"]),
                "odds_over_25": f_or_none(["odds_over_25", "over_25", "o25"]),
                "odds_under_25": f_or_none(["odds_under_25", "under_25", "u25"]),
                "odds_btts": f_or_none(["odds_btts", "btts_yes", "btts"]),
                "line_ou": float(r["line_ou"]) if "line_ou" in r and pd.notna(r["line_ou"]) else 2.5,
                "line_ah": float(r["line_ah"]) if "line_ah" in r and pd.notna(r["line_ah"]) else -0.5,
            }
            out[f"{canonical_team_key(h)}__{canonical_team_key(a)}"] = rec
        return out
    except Exception:
        return {}


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_open_matchday_history() -> pd.DataFrame:
    try:
        r = requests.get(OPEN_MATCHDAY_RESULTS_URL, timeout=10)
        if r.status_code == 200:
            return _normalize_history_df(pd.read_csv(io.StringIO(r.text)))
    except Exception:
        pass
    return pd.DataFrame(columns=["date", "home", "away", "home_goals", "away_goals", "comp_code"])


@st.cache_data(ttl=300, show_spinner=False)
def fetch_open_matchday_fixtures(date_iso: str) -> list[dict]:
    out = []
    try:
        r = requests.get(OPEN_MATCHDAY_FIXTURES_URL, timeout=10)
        if r.status_code != 200: return out
        df_f = pd.read_csv(io.StringIO(r.text))
        for idx, row in df_f.iterrows():
            if str(row.get("date") or row.get("match_date") or "").strip()[:10] != date_iso: continue
            h_n, a_n = str(row.get("home_team") or row.get("home") or "").strip(), str(row.get("away_team") or row.get("away") or "").strip()
            comp_code = _infer_comp_code(str(row.get("league") or row.get("competition") or ""), str(row.get("country") or ""))
            if not h_n or not a_n or comp_code not in ALL_COMPETITIONS: continue
            title, flag = ALL_COMPETITIONS[comp_code]
            hm_raw = str(row.get("time") or row.get("kickoff") or "14:00").strip()[:5]
            hg_v, ag_v = int(pd.to_numeric(row.get("home_goals"), errors="coerce") or 0), int(pd.to_numeric(row.get("away_goals"), errors="coerce") or 0)
            st_raw = str(row.get("status") or "").upper()
            norm_st = "FINISHED" if any(k in st_raw for k in ("FT", "FINISHED", "FINAL")) else ("IN_PLAY" if any(k in st_raw for k in ("LIVE", "IN_PLAY")) else "TIMED")
            out.append({
                "id": f"omd_{idx}_{comp_code}_{date_iso}", "utcDate": local_hm_to_utc_iso(date_iso, hm_raw if ":" in hm_raw else "14:00"),
                "status": norm_st, "competition": {"code": comp_code, "name": title}, "area": {"flag": flag},
                "homeTeam": {"name": h_n, "shortName": h_n, "crest": ""}, "awayTeam": {"name": a_n, "shortName": a_n, "crest": ""},
                "score": {"fullTime": {"home": hg_v, "away": ag_v}},
            })
    except Exception:
        pass
    return out


def parse_uploaded_history(uploaded_file) -> pd.DataFrame:
    if uploaded_file is None: return pd.DataFrame(columns=["date", "home", "away", "home_goals", "away_goals", "comp_code"])
    try:
        raw = uploaded_file.getvalue()
        if (uploaded_file.name or "").lower().endswith(".json"):
            payload = json.loads(raw.decode("utf-8"))
            records = payload.get("matches", payload) if isinstance(payload, dict) else payload
            return _normalize_history_df(pd.DataFrame(records))
        return _normalize_history_df(pd.read_csv(io.BytesIO(raw)))
    except Exception:
        return pd.DataFrame(columns=["date", "home", "away", "home_goals", "away_goals", "comp_code"])


@st.cache_data(ttl=120, show_spinner=False)
def fetch_fd_matches(token: str, date_from: str, date_to: str) -> list[dict]:
    if not token or not token.strip(): return []
    resp = requests.get(
        f"{FD_BASE_URL}/matches",
        headers={"X-Auth-Token": token.strip()},
        params={"dateFrom": date_from, "dateTo": date_to, "competitions": ",".join(FD_COMPETITIONS.keys())},
        timeout=10,
    )
    if resp.status_code == 401: raise ValueError("Token inválido (HTTP 401).")
    if resp.status_code == 429: raise ValueError("Límite de 10 req/min alcanzado.")
    resp.raise_for_status()
    return resp.json().get("matches", [])


@st.cache_data(ttl=120, show_spinner=False)
def fetch_thesportsdb_day_matches(date_iso: str) -> list[dict]:
    out = []
    try:
        r = requests.get(f"{THESPORTSDB_FREE_URL}/eventsday.php", params={"d": date_iso, "s": "Soccer"}, timeout=7)
        if r.status_code != 200: return out
        for ev in (r.json().get("events") or []):
            h_n, a_n = ev.get("strHomeTeam") or "", ev.get("strAwayTeam") or ""
            if not h_n or not a_n: continue
            league_raw = ev.get("strLeague") or "Otras competiciones"
            comp_code = _infer_comp_code(league_raw) or "OTRO"
            title = league_raw if comp_code == "OTRO" else ALL_COMPETITIONS.get(comp_code, (league_raw, ""))[0]
            flag = ALL_COMPETITIONS.get(comp_code, ("", ""))[1]
            hg_raw, ag_raw = ev.get("intHomeScore"), ev.get("intAwayScore")
            has_score = str(hg_raw).isdigit() and str(ag_raw).isdigit()
            st_str = (ev.get("strStatus") or "").upper()
            norm_st = "FINISHED" if any(k in st_str for k in ("FT", "FINISHED", "AET", "PEN")) else ("IN_PLAY" if has_score and st_str not in ("", "NS", "NOT STARTED") else "TIMED")
            out.append({
                "id": f"tsdb_{ev.get('idEvent', f'{h_n}_{a_n}')}", "utcDate": local_hm_to_utc_iso(ev.get("dateEvent") or date_iso, (ev.get("strTime") or "14:00:00")[:5]),
                "status": norm_st, "competition": {"code": comp_code, "name": title}, "area": {"flag": flag},
                "homeTeam": {"name": h_n, "shortName": h_n, "crest": ev.get("strHomeTeamBadge") or ""},
                "awayTeam": {"name": a_n, "shortName": a_n, "crest": ev.get("strAwayTeamBadge") or ""},
                "score": {"fullTime": {"home": int(hg_raw) if has_score else 0, "away": int(ag_raw) if has_score else 0}},
            })
    except Exception:
        pass
    return out


@st.cache_data(ttl=120, show_spinner=False)
def fetch_free_extra_matches(comp_codes: tuple[str, ...], date_list: tuple[str, ...]) -> list[dict]:
    espn_map: dict[str, tuple[list[str], str, str]] = {
        "PL": (["eng.1"], *ALL_COMPETITIONS["PL"]), "PD": (["esp.1"], *ALL_COMPETITIONS["PD"]),
        "SD": (["esp.2"], *ALL_COMPETITIONS["SD"]), "BL1": (["ger.1"], *ALL_COMPETITIONS["BL1"]),
        "SA": (["ita.1"], *ALL_COMPETITIONS["SA"]), "FL1": (["fra.1"], *ALL_COMPETITIONS["FL1"]),
        "PPL": (["por.1"], *ALL_COMPETITIONS["PPL"]), "CL": (["uefa.champions"], *ALL_COMPETITIONS["CL"]),
        "TUR_CUP": (["tur.cup", "tur.turkish_cup"], *ALL_COMPETITIONS["TUR_CUP"]),
        "EFL_TROPHY": (["eng.trophy", "eng.efl_trophy"], *ALL_COMPETITIONS["EFL_TROPHY"]),
        "ENG_L1": (["eng.3"], *ALL_COMPETITIONS["ENG_L1"]),
        "ITA_SUP": (["ita.super_cup"], *ALL_COMPETITIONS["ITA_SUP"]),
        "MX_W": (["mex.w.1", "mex.liga_mx_femenil"], *ALL_COMPETITIONS["MX_W"]),
    }
    for c_code, c_meta in CUP_META.items():
        espn_map[c_code] = ([c_meta[3]] + list(c_meta[4]), c_meta[0], c_meta[1])

    found, seen = [], set()
    expanded_dates = list(date_list)
    for d_str in date_list:
        try:
            d_next = (datetime.fromisoformat(d_str).date() + timedelta(days=1)).isoformat()
            if d_next not in expanded_dates: expanded_dates.append(d_next)
        except Exception:
            pass
    compact_dates = [d.replace("-", "") for d in expanded_dates]

    for code in comp_codes:
        if code not in espn_map: continue
        slugs, title, flag = espn_map[code]
        for slug in slugs:
            for c_date in compact_dates:
                try:
                    r = requests.get(f"{ESPN_BASE_URL}/{slug}/scoreboard", params={"dates": c_date}, timeout=6)
                    if r.status_code != 200: continue
                    for ev in r.json().get("events", []):
                        comps = ev.get("competitions", [])
                        if not comps: continue
                        competitors = comps[0].get("competitors", [])
                        home_c = next((c for c in competitors if c.get("homeAway") == "home"), None)
                        away_c = next((c for c in competitors if c.get("homeAway") == "away"), None)
                        if not home_c or not away_c: continue
                        h_n = home_c.get("team", {}).get("shortDisplayName") or home_c.get("team", {}).get("displayName", "Local")
                        a_n = away_c.get("team", {}).get("shortDisplayName") or away_c.get("team", {}).get("displayName", "Visita")
                        utc_dt = ev.get("date", "")
                        local_dt = parse_local_dt(utc_dt)
                        d_key = local_dt.strftime("%Y-%m-%d") if local_dt else utc_dt[:10]
                        key = match_pair_key(h_n, a_n, d_key)
                        if key in seen: continue
                        seen.add(key)
                        st_name = (comps[0].get("status", {}).get("type", {}).get("name") or "").upper()
                        if any(k in st_name for k in ("POSTPONED", "CANCELLED", "CANCELED")): continue
                        norm_st = "FINISHED" if any(k in st_name for k in ("FINAL", "FULL")) else ("IN_PLAY" if any(k in st_name for k in ("IN_PROGRESS", "HALFTIME")) else "TIMED")
                        found.append({
                            "id": f"espn_{ev.get('id', key)}", "utcDate": utc_dt, "status": norm_st,
                            "competition": {"code": code, "name": title}, "area": {"flag": flag},
                            "homeTeam": {"name": h_n, "shortName": h_n, "crest": home_c.get("team", {}).get("logo", "")},
                            "awayTeam": {"name": a_n, "shortName": a_n, "crest": away_c.get("team", {}).get("logo", "")},
                            "score": {"fullTime": {"home": int(home_c.get("score") or 0) if str(home_c.get("score", "")).isdigit() else 0, "away": int(away_c.get("score") or 0) if str(away_c.get("score", "")).isdigit() else 0}},
                        })
                except Exception:
                    pass
    return found


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_finished_by_comp_with_meta(comp_code: str, token: str) -> tuple[pd.DataFrame, list[str]]:
    target_code = CUP_META[comp_code][2] if comp_code in CUP_META else comp_code
    rows, sources = [], []
    if target_code in FD_COMPETITIONS and token and token.strip():
        try:
            resp = requests.get(f"{FD_BASE_URL}/competitions/{target_code}/matches", headers={"X-Auth-Token": token.strip()}, params={"status": "FINISHED"}, timeout=10)
            if resp.status_code == 429:
                time.sleep(2)
                resp = requests.get(f"{FD_BASE_URL}/competitions/{target_code}/matches", headers={"X-Auth-Token": token.strip()}, params={"status": "FINISHED"}, timeout=10)
            if resp.status_code == 200:
                cnt = 0
                for m in resp.json().get("matches", []):
                    ft = m.get("score", {}).get("fullTime", {})
                    hg, ag, hn, an = ft.get("home"), ft.get("away"), m.get("homeTeam", {}).get("name"), m.get("awayTeam", {}).get("name")
                    if hg is not None and ag is not None and hn and an:
                        rows.append({"date": (m.get("utcDate") or "")[:10], "home": hn, "away": an, "home_goals": int(hg), "away_goals": int(ag), "comp_code": target_code})
                        cnt += 1
                if cnt: sources.append(f"football-data.org ({cnt})")
        except Exception:
            pass
    for of_url in OPENFOOTBALL_MULTI_URLS.get(target_code, []):
        try:
            r_of = requests.get(of_url, timeout=8)
            if r_of.status_code == 200:
                cnt = 0
                for m in r_of.json().get("matches", []):
                    ft = m.get("score", {}).get("ft") if isinstance(m.get("score"), dict) else None
                    hn, an = m.get("team1"), m.get("team2")
                    if ft and len(ft) == 2 and hn and an:
                        rows.append({"date": m.get("date") or "", "home": hn, "away": an, "home_goals": int(ft[0]), "away_goals": int(ft[1]), "comp_code": target_code})
                        cnt += 1
                if cnt: sources.append(f"openfootball {of_url.split('/')[-2]} ({cnt})")
        except Exception:
            pass
    df_omd = fetch_open_matchday_history()
    if not df_omd.empty:
        sub = df_omd[df_omd["comp_code"] == target_code]
        if not sub.empty:
            for _, r_o in sub.iterrows():
                rows.append({"date": str(r_o.get("date") or ""), "home": str(r_o["home"]), "away": str(r_o["away"]), "home_goals": int(r_o["home_goals"]), "away_goals": int(r_o["away_goals"]), "comp_code": target_code})
            sources.append(f"open-matchday ({len(sub)})")
    return pd.DataFrame(rows), (sources or ["Sin historial real"])


def compute_team_form_and_rest(df: pd.DataFrame, team_name: str, match_date_iso: str) -> tuple[list[str], str]:
    if df is None or df.empty: return [], "N/D"
    sub = df[df["home"].apply(lambda x: teams_match_loosely(team_name, str(x))) | df["away"].apply(lambda x: teams_match_loosely(team_name, str(x)))].copy()
    if sub.empty: return [], "N/D"
    if "date" in sub.columns and sub["date"].astype(str).str.len().ge(8).any(): sub = sub.sort_values("date")
    letters = []
    for _, row in sub.tail(5).iterrows():
        is_h = teams_match_loosely(team_name, str(row["home"]))
        gf, ga = (int(row["home_goals"]), int(row["away_goals"])) if is_h else (int(row["away_goals"]), int(row["home_goals"]))
        letters.append("G" if gf > ga else ("E" if gf == ga else "P"))
    rest = "N/D"
    if "date" in sub.columns:
        prevs = [str(d)[:10] for d in sub["date"].tolist() if len(str(d)[:10]) == 10 and str(d)[:10] < match_date_iso]
        if prevs:
            try: rest = f"{max(0, (datetime.fromisoformat(match_date_iso).date() - datetime.fromisoformat(max(prevs)).date()).days)}d"
            except Exception: pass
    return letters, rest


def fetch_h2h_last_5(home_team: str, away_team: str, df_comp: pd.DataFrame, df_custom: pd.DataFrame) -> list[dict]:
    items, seen = [], set()
    df_omd = fetch_open_matchday_history()
    for src in [df_custom, df_omd, df_comp]:
        if src is None or src.empty or not {"home", "away", "home_goals", "away_goals"}.issubset(src.columns): continue
        for _, r in src.iterrows():
            eh, ea = str(r["home"]), str(r["away"])
            if (teams_match_loosely(home_team, eh) and teams_match_loosely(away_team, ea)) or (teams_match_loosely(home_team, ea) and teams_match_loosely(away_team, eh)):
                key = f"{r.get('date', '')}_{match_pair_key(eh, ea)}_{r['home_goals']}_{r['away_goals']}"
                if key not in seen:
                    seen.add(key)
                    items.append({"date": str(r.get("date") or ""), "home": eh, "away": ea, "home_goals": int(r["home_goals"]), "away_goals": int(r["away_goals"])})
    items.sort(key=lambda x: x.get("date") or "", reverse=True)
    return items[:5]


def compute_ratings(df: pd.DataFrame, home_team: str, away_team: str, is_cup: bool, inj_h: float, inj_a: float, weather: str) -> MatchRatings:
    if df is None or len(df) < 10:
        return MatchRatings(1.15 if is_cup else 1.25, 1.15 if is_cup else 1.05, 0, 0.15, "DATOS LIMITADOS")
    df_s = df.sort_values("date").reset_index(drop=True) if "date" in df.columns else df.copy()
    n = len(df_s)
    w = np.array([0.965 ** (n - 1 - i) for i in range(n)], dtype=float)
    w /= w.sum()
    base_h = float(np.clip(np.sum(df_s["home_goals"].to_numpy(dtype=float) * w), 0.75, 1.95))
    base_a = float(np.clip(np.sum(df_s["away_goals"].to_numpy(dtype=float) * w), 0.65, 1.75))

    h_home = df_s[df_s["home"].apply(lambda x: teams_match_loosely(home_team, str(x)))]
    a_away = df_s[df_s["away"].apply(lambda x: teams_match_loosely(away_team, str(x)))]
    h_any = df_s[df_s["home"].apply(lambda x: teams_match_loosely(home_team, str(x))) | df_s["away"].apply(lambda x: teams_match_loosely(home_team, str(x)))]
    a_any = df_s[df_s["home"].apply(lambda x: teams_match_loosely(away_team, str(x))) | df_s["away"].apply(lambda x: teams_match_loosely(away_team, str(x)))]

    prior = 4.0 if is_cup else 3.0
    h_att = ((float(h_home["home_goals"].mean() / base_h) if not h_home.empty else 1.0) * len(h_home) + prior) / (len(h_home) + prior)
    h_def = ((float(h_home["away_goals"].mean() / base_a) if not h_home.empty else 1.0) * len(h_home) + prior) / (len(h_home) + prior)
    a_att = ((float(a_away["away_goals"].mean() / base_a) if not a_away.empty else 1.0) * len(a_away) + prior) / (len(a_away) + prior)
    a_def = ((float(a_away["home_goals"].mean() / base_h) if not a_away.empty else 1.0) * len(a_away) + prior) / (len(a_away) + prior)

    lam_h = float(np.clip(h_att * a_def * base_h, 0.35, 3.20))
    lam_a = float(np.clip(a_att * h_def * base_a, 0.25, 2.85))
    if inj_h > 0: lam_h = float(np.clip(lam_h * (1.0 - inj_h), 0.25, 3.20))
    if inj_a > 0: lam_a = float(np.clip(lam_a * (1.0 - inj_a), 0.25, 2.85))
    if weather == "Lluvia fuerte / Viento": lam_h, lam_a = float(np.clip(lam_h * 0.88, 0.25, 3.20)), float(np.clip(lam_a * 0.88, 0.25, 2.85))
    elif weather == "Calor intenso": lam_h, lam_a = float(np.clip(lam_h * 0.94, 0.25, 3.20)), float(np.clip(lam_a * 0.94, 0.25, 2.85))

    obs_cnt = len(h_any) + len(a_any)
    return MatchRatings(lam_h, lam_a, obs_cnt, float(np.clip(obs_cnt / 24.0, 0.15, 1.0)), None if obs_cnt >= 8 else f"DATOS LIMITADOS ({obs_cnt})")


def no_vig_probs(odds_list: list[float | None]) -> list[float] | None:
    if any(o is None or o <= 1.0 for o in odds_list): return None
    inv = [1.0 / float(o) for o in odds_list]
    s = sum(inv)
    return [x / s for x in inv]


def kelly_quarter_capped(prob: float, odds: float | None, cap: float = 0.025) -> float:
    if odds is None or odds <= 1.0: return 0.0
    b = odds - 1.0
    q = 1.0 - prob
    full_k = (b * prob - q) / b
    return float(np.clip(full_k * 0.25, 0.0, cap))


def analyze_match_poisson(
    df: pd.DataFrame, h2h_list: list[dict], home_team: str, away_team: str,
    is_cup: bool, is_live: bool, live_hg: int, live_ag: int, live_min: int,
    inj_h: float, inj_a: float, weather: str, odds_rec: dict, max_goals: int = 7,
) -> dict:
    ratings = compute_ratings(df, home_team, away_team, is_cup, inj_h, inj_a, weather)
    lam_h, lam_a = ratings.lam_home, ratings.lam_away
    if len(h2h_list) >= 3:
        h_pts = [int(it["home_goals"]) if teams_match_loosely(home_team, it["home"]) else int(it["away_goals"]) for it in h2h_list]
        a_pts = [int(it["away_goals"]) if teams_match_loosely(home_team, it["home"]) else int(it["home_goals"]) for it in h2h_list]
        lam_h = float(np.clip(0.88 * lam_h + 0.12 * float(np.mean(h_pts)), 0.35, 3.20))
        lam_a = float(np.clip(0.88 * lam_a + 0.12 * float(np.mean(a_pts)), 0.25, 2.85))

    r = np.arange(0, max_goals + 1)
    if is_live:
        rem = float(np.clip((90.0 - float(live_min)) / 90.0, 0.03, 1.0))
        rem_h, rem_a = max(0.05, lam_h * rem), max(0.05, lam_a * rem)
        mat = np.zeros((max_goals + 1, max_goals + 1), dtype=float)
        for i in range(live_hg, max_goals + 1):
            for j in range(live_ag, max_goals + 1):
                mat[i, j] = float(poisson.pmf(i - live_hg, rem_h) * poisson.pmf(j - live_ag, rem_a))
        mat = mat / mat.sum() if mat.sum() > 0 else mat
        exp_total = float(live_hg + live_ag + rem_h + rem_a)
    else:
        mat = np.outer(poisson.pmf(r, lam_h), poisson.pmf(r, lam_a))
        rho = -0.10 if is_cup else -0.07
        if lam_h > 0 and lam_a > 0:
            mat[0, 0] = max(1e-6, mat[0, 0] * (1.0 - lam_h * lam_a * rho))
            mat[1, 0] = max(1e-6, mat[1, 0] * (1.0 + lam_a * rho))
            mat[0, 1] = max(1e-6, mat[0, 1] * (1.0 + lam_h * rho))
            mat[1, 1] = max(1e-6, mat[1, 1] * (1.0 - rho))
        mat /= mat.sum()
        exp_total = lam_h + lam_a

    p_home, p_draw, p_away = float(np.tril(mat, -1).sum()), float(np.trace(mat)), float(np.triu(mat, 1).sum())
    tot_g = np.add.outer(r, r)
    line_ou = float(odds_rec.get("line_ou") or 2.5)
    p_over_line = float(mat[tot_g > line_ou].sum())
    p_under_line = float(mat[tot_g < line_ou].sum())
    p_btts = float(np.clip((1.0 - float(np.sum(mat[0, :]))) * (1.0 - float(np.sum(mat[:, 0]))), 0.08, 0.90))

    line_ah = float(odds_rec.get("line_ah") or -0.5)
    diff_g = np.subtract.outer(r, r)
    p_ah_home = float(mat[(diff_g + line_ah) > 0].sum())
    p_ah_away = float(mat[(diff_g + line_ah) < 0].sum())

    corners_h = float(np.clip(4.2 + 0.95 * lam_h + (0.3 if weather == "Lluvia fuerte / Viento" else 0.0), 3.5, 7.5))
    corners_a = float(np.clip(3.4 + 0.85 * lam_a + (0.3 if weather == "Lluvia fuerte / Viento" else 0.0), 2.8, 6.5))
    exp_corners = corners_h + corners_a
    cards_h = float(np.clip(1.8 + (0.35 if is_cup else 0.0) + inj_h * 1.5, 1.2, 3.6))
    cards_a = float(np.clip(2.0 + (0.40 if is_cup else 0.0) + inj_a * 1.5, 1.4, 3.8))
    exp_cards = cards_h + cards_a

    cur_1x2 = [odds_rec.get("odds_1"), odds_rec.get("odds_x"), odds_rec.get("odds_2")]
    close_1x2 = [odds_rec.get("close_1"), odds_rec.get("close_x"), odds_rec.get("close_2")]
    nv_1x2 = no_vig_probs(cur_1x2)
    has_real_1x2 = any(o is not None and o > 1.0 for o in cur_1x2)

    labels_1x2 = [f"{home_team} (1)", "Empate (X)", f"{away_team} (2)"]
    probs_1x2 = [p_home, p_draw, p_away]
    cards = []
    for idx_i, (lbl, p_mod, od) in enumerate(zip(labels_1x2, probs_1x2, cur_1x2)):
        has_od = od is not None and od > 1.0
        p_nv = nv_1x2[idx_i] if nv_1x2 else None
        ev = ((p_mod * od) - 1.0) if has_od else None
        stake = kelly_quarter_capped(p_mod, od) if (has_od and ev is not None and ev > 0) else 0.0
        cards.append({"label": lbl, "p_model": p_mod, "p_novig": p_nv, "odds": od if has_od else None, "ev": ev, "stake_pct": stake * 100.0})

    single_options = [
        {"label": f"{home_team} (1)", "market": "1X2", "prob": p_home, "odds": cur_1x2[0], "idx_1x2": 0, "edge": p_home - 0.42},
        {"label": "Empate (X)", "market": "1X2", "prob": p_draw, "odds": cur_1x2[1], "idx_1x2": 1, "edge": p_draw - 0.27},
        {"label": f"{away_team} (2)", "market": "1X2", "prob": p_away, "odds": cur_1x2[2], "idx_1x2": 2, "edge": p_away - 0.31},
        {"label": f"Más {line_ou:.1f} Goles", "market": "Goles O/U", "prob": p_over_line, "odds": odds_rec.get("odds_over_25"), "idx_1x2": None, "edge": p_over_line - 0.50},
        {"label": f"Menos {line_ou:.1f} Goles", "market": "Goles O/U", "prob": p_under_line, "odds": odds_rec.get("odds_under_25"), "idx_1x2": None, "edge": p_under_line - 0.50},
        {"label": "BTTS Sí", "market": "Ambos Anotan", "prob": p_btts, "odds": odds_rec.get("odds_btts"), "idx_1x2": None, "edge": p_btts - 0.50},
    ]
    for opt in single_options:
        od = opt["odds"]
        opt["ev"] = ((opt["prob"] * od) - 1.0) if (od is not None and od > 1.0) else None

    real_ev_opts = [o for o in single_options if o["ev"] is not None and o["ev"] >= 0.03 and o["prob"] >= 0.35]
    best_opt = max(real_ev_opts, key=lambda o: o["ev"]) if real_ev_opts else max(single_options, key=lambda o: o["edge"])

    dc_alt = None
    if (p_home + p_draw) >= 0.74 and p_home >= p_away:
        dc_alt = f"1X ({(p_home+p_draw)*100:.0f}%)"
    elif (p_away + p_draw) >= 0.74 and p_away > p_home:
        dc_alt = f"X2 ({(p_away+p_draw)*100:.0f}%)"

    pick_label, pick_market, pick_prob, pick_odds, pick_ev = best_opt["label"], best_opt["market"], best_opt["prob"], best_opt["odds"], best_opt["ev"]
    pick_stake = kelly_quarter_capped(pick_prob, pick_odds) * 100.0 if (pick_odds and pick_ev and pick_ev > 0) else 0.0
    best_idx = int(np.argmax(probs_1x2))

    clv_pct = None
    idx_c = best_opt.get("idx_1x2")
    if pick_odds and idx_c is not None and close_1x2[idx_c] and close_1x2[idx_c] > 1.0:
        clv_pct = ((pick_odds / close_1x2[idx_c]) - 1.0) * 100.0

    multi_rows = [
        {"Mercado": f"{home_team} (1)", "Modelo": f"{p_home*100:.1f}%", "Cuota": f"{cur_1x2[0]:.2f}" if cur_1x2[0] else "—", "EV": f"{((p_home*cur_1x2[0])-1)*100:+.1f}%" if cur_1x2[0] else "N/D", "Stake": f"{kelly_quarter_capped(p_home, cur_1x2[0])*100:.2f}%" if cur_1x2[0] else "—"},
        {"Mercado": "Empate (X)", "Modelo": f"{p_draw*100:.1f}%", "Cuota": f"{cur_1x2[1]:.2f}" if cur_1x2[1] else "—", "EV": f"{((p_draw*cur_1x2[1])-1)*100:+.1f}%" if cur_1x2[1] else "N/D", "Stake": f"{kelly_quarter_capped(p_draw, cur_1x2[1])*100:.2f}%" if cur_1x2[1] else "—"},
        {"Mercado": f"{away_team} (2)", "Modelo": f"{p_away*100:.1f}%", "Cuota": f"{cur_1x2[2]:.2f}" if cur_1x2[2] else "—", "EV": f"{((p_away*cur_1x2[2])-1)*100:+.1f}%" if cur_1x2[2] else "N/D", "Stake": f"{kelly_quarter_capped(p_away, cur_1x2[2])*100:.2f}%" if cur_1x2[2] else "—"},
        {"Mercado": f"AH {home_team} {line_ah:+.1f}", "Modelo": f"{p_ah_home*100:.1f}%", "Cuota": "—", "EV": "N/D", "Stake": "—"},
        {"Mercado": f"AH {away_team} {-line_ah:+.1f}", "Modelo": f"{p_ah_away*100:.1f}%", "Cuota": "—", "EV": "N/D", "Stake": "—"},
        {"Mercado": f"Más {line_ou:.1f} Goles", "Modelo": f"{p_over_line*100:.1f}%", "Cuota": f"{odds_rec['odds_over_25']:.2f}" if odds_rec.get("odds_over_25") else "—", "EV": f"{((p_over_line*odds_rec['odds_over_25'])-1)*100:+.1f}%" if odds_rec.get("odds_over_25") else "N/D", "Stake": f"{kelly_quarter_capped(p_over_line, odds_rec.get('odds_over_25'))*100:.2f}%" if odds_rec.get("odds_over_25") else "—"},
        {"Mercado": f"Menos {line_ou:.1f} Goles", "Modelo": f"{p_under_line*100:.1f}%", "Cuota": f"{odds_rec['odds_under_25']:.2f}" if odds_rec.get("odds_under_25") else "—", "EV": f"{((p_under_line*odds_rec['odds_under_25'])-1)*100:+.1f}%" if odds_rec.get("odds_under_25") else "N/D", "Stake": f"{kelly_quarter_capped(p_under_line, odds_rec.get('odds_under_25'))*100:.2f}%" if odds_rec.get("odds_under_25") else "—"},
        {"Mercado": "BTTS Sí", "Modelo": f"{p_btts*100:.1f}%", "Cuota": f"{odds_rec['odds_btts']:.2f}" if odds_rec.get("odds_btts") else "—", "EV": f"{((p_btts*odds_rec['odds_btts'])-1)*100:+.1f}%" if odds_rec.get("odds_btts") else "N/D", "Stake": f"{kelly_quarter_capped(p_btts, odds_rec.get('odds_btts'))*100:.2f}%" if odds_rec.get("odds_btts") else "—"},
        {"Mercado": "Córners (est. ritmo)", "Modelo": f"~{exp_corners:.1f} ({corners_h:.1f} / {corners_a:.1f})", "Cuota": "—", "EV": "EST.", "Stake": "—"},
        {"Mercado": "Tarjetas (est. ritmo)", "Modelo": f"~{exp_cards:.1f} ({cards_h:.1f} / {cards_a:.1f})", "Cuota": "—", "EV": "EST.", "Stake": "—"},
    ]

    tags = []
    if pick_prob >= 0.60: tags.append("FAVORITO")
    if pick_ev is not None and pick_ev >= 0.03 and pick_prob >= 0.35: tags.append("VALOR")
    if not has_real_1x2: tags.append("SIN CUOTA REAL")
    if ratings.warning is not None: tags.append("DATOS LIMITADOS")

    sub_mat = mat[:5, :5] * 100.0
    top_scores = sorted(((float(sub_mat[i, j]), f"{i}-{j}") for i in range(5) for j in range(5)), reverse=True)[:3]

    h2h_goals = [int(it["home_goals"]) + int(it["away_goals"]) for it in h2h_list]
    h2h_btts = [1 for it in h2h_list if int(it["home_goals"]) > 0 and int(it["away_goals"]) > 0]
    h2h_summary = {"n": len(h2h_list), "avg_goals": float(np.mean(h2h_goals)) if h2h_goals else None, "btts_pct": (len(h2h_btts) / len(h2h_list) * 100.0) if h2h_list else None}

    return {
        "ratings": ratings, "lam_h": lam_h, "lam_a": lam_a, "exp_total": exp_total,
        "corners_h": corners_h, "corners_a": corners_a, "exp_corners": exp_corners,
        "cards_h": cards_h, "cards_a": cards_a, "exp_cards": exp_cards,
        "p_home": p_home, "p_draw": p_draw, "p_away": p_away, "p_btts": p_btts,
        "line_ou": line_ou, "line_ah": line_ah, "p_ah_home": p_ah_home, "p_ah_away": p_ah_away,
        "cards": cards, "best_idx": best_idx, "has_real_1x2": has_real_1x2,
        "cur_1x2": cur_1x2, "close_1x2": close_1x2, "nv_1x2": nv_1x2,
        "pick_label": pick_label, "pick_market": pick_market, "pick_prob": pick_prob,
        "pick_odds": pick_odds, "pick_ev": pick_ev, "pick_stake": pick_stake, "clv_pct": clv_pct,
        "dc_alt": dc_alt, "tags": tags, "multi_rows": multi_rows,
        "heat_mat": sub_mat, "top_scores": top_scores,
        "h2h_list": h2h_list, "h2h_summary": h2h_summary,
    }


def render_dark_multi_table(rows: list[dict]) -> str:
    trs = []
    for r in rows:
        ev = r["EV"]
        ev_cls = "ev-pill-pos" if ev.startswith("+") else ("ev-pill-neg" if ev.startswith("-") else "ev-pill-na")
        trs.append(f"<tr><td><b>{html.escape(r['Mercado'])}</b></td><td>{html.escape(r['Modelo'])}</td><td>{html.escape(r['Cuota'])}</td><td><span class='{ev_cls}'>{html.escape(ev)}</span></td><td>{html.escape(r['Stake'])}</td></tr>")
    return '<div class="dark-tbl-wrap"><table class="dark-tbl"><thead><tr><th>Mercado</th><th>Modelo</th><th>Cuota</th><th>EV</th><th>Stake 0.25K</th></tr></thead><tbody>' + "".join(trs) + "</tbody></table></div>"


def render_dark_heatmap(mat_pct: np.ndarray) -> str:
    max_v = max(float(np.max(mat_pct)), 1.0)
    hdr = "".join(f"<th>Visita {j}</th>" for j in range(5))
    body = []
    for i in range(5):
        tds = [f"<th>Local {i}</th>"]
        for j in range(5):
            val = float(mat_pct[i, j])
            alpha = 0.08 + 0.55 * (val / max_v)
            tds.append(f"<td style='background:rgba(22,224,136,{alpha:.2f});'>{val:.1f}%</td>")
        body.append(f"<tr>{''.join(tds)}</tr>")
    return '<div class="dark-tbl-wrap"><table class="heat-tbl"><thead><tr><th>Local \\ Visita</th>' + hdr + "</tr></thead><tbody>" + "".join(body) + "</tbody></table></div>"


def evaluate_pick_hit(pick_label: str, hg: int, ag: int) -> bool | None:
    u = pick_label.upper()
    if u.startswith("1X"): return hg >= ag
    if u.startswith("X2"): return ag >= hg
    if "(1)" in u or "(L)" in u: return hg > ag
    if "(2)" in u or "(V)" in u: return ag > hg
    if "EMPATE" in u: return hg == ag
    if "BTTS" in u: return hg > 0 and ag > 0
    if "MÁS " in u or "MAS " in u:
        try: return (hg + ag) > float(u.split()[1])
        except Exception: return None
    if "MENOS " in u:
        try: return (hg + ag) < float(u.split()[1])
        except Exception: return None
    return None


def compute_audit(evaluated: list[dict]) -> dict:
    if not evaluated: return {"n": 0, "brier": None, "hit_pct": None, "roi_pct": None, "clv_pct": None}
    probs = np.array([x["prob"] for x in evaluated], dtype=float)
    hits = np.array([1.0 if x["hit"] else 0.0 for x in evaluated], dtype=float)
    real_bets = [x for x in evaluated if x.get("odds") and x["odds"] > 1.0]
    roi = float(np.mean([((x["odds"] - 1.0) if x["hit"] else -1.0) for x in real_bets]) * 100.0) if real_bets else None
    clvs = [x["clv"] for x in evaluated if x.get("clv") is not None]
    return {"n": len(evaluated), "brier": float(np.mean((probs - hits) ** 2)), "hit_pct": float(np.mean(hits) * 100.0), "roi_pct": roi, "clv_pct": float(np.mean(clvs)) if clvs else None}


def render_badges(tags: list[str]) -> str:
    out = []
    for t in tags:
        if t == "FAVORITO": out.append('<span class="badge-fav">★ FAVORITO</span>')
        elif t == "VALOR": out.append('<span class="badge-val">🎯 VALOR REAL</span>')
        else: out.append(f'<span class="badge-warn">⚠ {html.escape(t)}</span>')
    return f'<div class="badges-row">{"".join(out)}</div>'


def _match_richness(m: dict) -> tuple[int, int]:
    h_n = m.get("homeTeam", {}).get("name") or ""
    a_n = m.get("awayTeam", {}).get("name") or ""
    st = str(m.get("status") or "").upper()
    live_score = 1 if st in ("IN_PLAY", "PAUSED", "FINISHED") else 0
    return (live_score, len(h_n) + len(a_n))


def _entry_richness(item: dict) -> tuple[int, int]:
    lbl = str(item.get("time_lbl") or "")
    live_score = 1 if (lbl.startswith("LIVE") or lbl.startswith("FT")) else 0
    return (live_score, len(str(item.get("h") or "")) + len(str(item.get("a") or "")))


def main() -> None:
    for k, v in [("selected_leagues", DEFAULT_LEAGUES.copy()), ("selected_day_idx", 1), ("only_live", False), ("active_match_key", None), ("odds_overrides", {})]:
        if k not in st.session_state: st.session_state[k] = v

    with st.sidebar:
        st.header("Configuración")
        api_token = st.text_input("API Token (football-data.org)", value=get_secret_or_default("FOOTBALL_DATA_API_KEY"), type="password")
        only_ev_real = st.checkbox("Solo con cuota real y EV ≥ +3%", value=False)
        inj_h = st.slider("Bajas Local (%)", 0, 35, 0, 5) / 100.0
        inj_a = st.slider("Bajas Visita (%)", 0, 35, 0, 5) / 100.0
        weather = st.selectbox("Clima", ["Normal", "Calor intenso", "Lluvia fuerte / Viento"])
        st.markdown("**Cuotas reales (opcional)**")
        st.download_button("⬇ Plantilla cuotas.csv", "home,away,odds_1,odds_x,odds_2,odds_over_25,odds_under_25,odds_btts,line_ou,line_ah\nBraga,Acad. Viseu,1.65,3.80,5.20,1.90,1.90,1.85,2.5,-0.75\n", "cuotas_plantilla.csv", "text/csv", use_container_width=True)
        uploaded_odds = st.file_uploader("Subir cuotas (CSV / JSON)", type=["csv", "json"], label_visibility="collapsed")
        file_odds_map = parse_uploaded_odds(uploaded_odds)
        st.markdown("**Historial H2H propio (opcional)**")
        st.download_button("⬇ Plantilla historial.csv", "date,home,away,home_goals,away_goals,league\n2025-02-10,Braga,Acad. Viseu,2,0,Primeira Liga\n", "historial_plantilla.csv", "text/csv", use_container_width=True)
        uploaded_hist = st.file_uploader("Subir historial (CSV / JSON)", type=["csv", "json"], label_visibility="collapsed")
        df_custom_hist = parse_uploaded_history(uploaded_hist)
        if st.button("🔄 Actualizar datos", use_container_width=True):
            st.cache_data.clear()
            st.rerun()
        st.multiselect("Ligas y copas", list(ALL_COMPETITIONS.keys()), key="selected_leagues", format_func=lambda c: ALL_COMPETITIONS[c][0])

    st.markdown(
        '<div class="top-brand-bar"><div><div class="brand-main">BULLET.io</div>'
        '<div class="brand-sub">LOCAL VS VISITA · 1X2 · H2H · HÁNDICAP · GOLES O/U · CÓRNER/TARJETAS (EST.)</div>'
        '<div class="brand-formula"><span>Deduplicado estricto:</span> Fusiona partidos repetidos entre fuentes sin importar liga o hora.</div></div>'
        '<div class="right-status-pill">⚡ Gratis · Tema Oscuro</div></div>',
        unsafe_allow_html=True,
    )

    DAYS_ES = ["LUN", "MAR", "MIÉ", "JUE", "VIE", "SÁB", "DOM"]
    now_local = datetime.now(LOCAL_TZ)
    today_local = now_local.date()
    date_options = [today_local + timedelta(days=o) for o in (-1, 0, 1, 2, 3)]
    chosen_date = date_options[st.session_state.selected_day_idx]

    fd_matches, fd_err = [], None
    if api_token:
        try: fd_matches = fetch_fd_matches(api_token, chosen_date.isoformat(), (chosen_date + timedelta(days=1)).isoformat())
        except Exception as exc: fd_err = str(exc)

    extra_matches = fetch_free_extra_matches(tuple(st.session_state.selected_leagues), (chosen_date.isoformat(),))
    tsdb_matches = fetch_thesportsdb_day_matches(chosen_date.isoformat())
    omd_fixtures = fetch_open_matchday_fixtures(chosen_date.isoformat())
    all_matches = fd_matches + extra_matches + tsdb_matches + omd_fixtures
    live_matches = [m for m in all_matches if m.get("status") in ("IN_PLAY", "PAUSED")]

    with st.sidebar:
        st.caption(f"Fuentes hoy: FD={len(fd_matches)} · ESPN={len(extra_matches)} · TSDB={len(tsdb_matches)} · OMD={len(omd_fixtures)}")
        if fd_err: st.caption(f"Aviso FD: {fd_err}")

    left_col, right_col = st.columns([1.15, 2.35], gap="large")
    evaluated_log, verified_hits, alerts_log, raw_entries = [], [], [], []

    with left_col:
        st.markdown('<div class="panel-box"><div class="panel-title">📅 PARTIDOS DISPONIBLES</div><div class="panel-desc">Selecciona fecha, liga y partido</div>', unsafe_allow_html=True)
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
        search_q = c_l2.text_input("Buscar", placeholder="Equipo o liga...", label_visibility="collapsed").strip().lower()
        st.markdown("</div>", unsafe_allow_html=True)

        best_by_key: dict[str, dict] = {}
        dup_removed = 0
        for m in all_matches:
            comp_code = m.get("competition", {}).get("code") or "OTRO"
            if st.session_state.selected_leagues and comp_code not in st.session_state.selected_leagues and comp_code != "OTRO":
                continue
            status_val = (m.get("status") or "").upper()
            if status_val in ("POSTPONED", "CANCELLED", "CANCELED", "SUSPENDED"): continue
            local_dt = parse_local_dt(m.get("utcDate", ""))
            if st.session_state.only_live and status_val not in ("IN_PLAY", "PAUSED"): continue
            if not st.session_state.only_live and local_dt is not None and local_dt.date() != chosen_date: continue
            h_n = m.get("homeTeam", {}).get("name") or m.get("homeTeam", {}).get("shortName") or ""
            a_n = m.get("awayTeam", {}).get("name") or m.get("awayTeam", {}).get("shortName") or ""
            comp_title = m.get("competition", {}).get("name") or ALL_COMPETITIONS.get(comp_code, (comp_code, ""))[0]
            if search_q and search_q not in h_n.lower() and search_q not in a_n.lower() and search_q not in comp_title.lower(): continue
            d_key = local_dt.strftime("%Y-%m-%d") if local_dt else chosen_date.isoformat()
            dedup_key = match_pair_key(h_n, a_n, d_key)
            if dedup_key in best_by_key:
                dup_removed += 1
                if _match_richness(m) > _match_richness(best_by_key[dedup_key]):
                    best_by_key[dedup_key] = m
            else:
                best_by_key[dedup_key] = m

        day_matches = list(best_by_key.values())
        with st.sidebar:
            st.caption(f"Duplicados fusionados: {dup_removed}")

        grouped: dict[str, list[dict]] = {}
        for m in day_matches:
            grouped.setdefault(m.get("competition", {}).get("name") or ALL_COMPETITIONS.get(m.get("competition", {}).get("code") or "OTRO", ("OTRO", ""))[0], []).append(m)

        for title, ms in grouped.items():
            comp_code = ms[0].get("competition", {}).get("code") or "OTRO"
            with st.expander(f"{title} ({len(ms)})", expanded=len(grouped) <= 6):
                df_hist, sources = fetch_finished_by_comp_with_meta(comp_code, api_token)
                is_cup = comp_code in CUP_CODES
                for m in ms:
                    h_n = m.get("homeTeam", {}).get("name") or m.get("homeTeam", {}).get("shortName") or "Local"
                    a_n = m.get("awayTeam", {}).get("name") or m.get("awayTeam", {}).get("shortName") or "Visita"
                    status = str(m.get("status") or "TIMED").upper()
                    local_dt = parse_local_dt(m.get("utcDate", ""))
                    d_key = local_dt.strftime("%Y-%m-%d") if local_dt else chosen_date.isoformat()
                    ft = m.get("score", {}).get("fullTime", {})
                    hg_v, ag_v = int(ft.get("home") or 0), int(ft.get("away") or 0)
                    elapsed = ((now_local - local_dt).total_seconds() / 60.0) if local_dt else 0.0
                    is_fin = any(k in status for k in ("FINISHED", "FT", "FINAL")) or (elapsed >= 1.0 and (hg_v + ag_v) > 0 and status not in ("TIMED", "SCHEDULED"))
                    is_live_m = (not is_fin) and (status in ("IN_PLAY", "PAUSED") or (0.0 < elapsed < 120.0 and (hg_v + ag_v) > 0))
                    m_key = match_pair_key(h_n, a_n, d_key)
                    odds_rec = dict(file_odds_map.get(f"{canonical_team_key(h_n)}__{canonical_team_key(a_n)}") or {})
                    odds_rec.update(st.session_state.odds_overrides.get(m_key, {}))

                    h2h = fetch_h2h_last_5(h_n, a_n, df_hist, df_custom_hist)
                    pred = analyze_match_poisson(df_hist, h2h, h_n, a_n, is_cup, is_live_m, hg_v, ag_v, int(np.clip(elapsed, 1, 90)), inj_h, inj_a, weather, odds_rec)
                    if only_ev_real and not (pred["has_real_1x2"] and pred["pick_ev"] is not None and pred["pick_ev"] >= 0.03):
                        continue

                    h_form, h_rest = compute_team_form_and_rest(df_hist, h_n, chosen_date.isoformat())
                    a_form, a_rest = compute_team_form_and_rest(df_hist, a_n, chosen_date.isoformat())
                    hit = evaluate_pick_hit(pred["pick_label"], hg_v, ag_v) if is_fin else None
                    if is_fin and hit is not None:
                        evaluated_log.append({"prob": pred["pick_prob"], "odds": pred["pick_odds"], "hit": bool(hit), "clv": pred["clv_pct"]})
                        if hit: verified_hits.append({"comp": title, "h": h_n, "a": a_n, "hg": hg_v, "ag": ag_v, "pick": pred["pick_label"], "odds": pred["pick_odds"]})
                    if "VALOR" in pred["tags"]:
                        alerts_log.append(f"<b>{html.escape(h_n)} vs {html.escape(a_n)}:</b> Valor real en {html.escape(pred['pick_label'])} (EV {pred['pick_ev']*100:+.1f}% · Kelly {pred['pick_stake']:.2f}%)")

                    time_lbl = f"FT {hg_v}-{ag_v}" if is_fin else (f"LIVE {hg_v}-{ag_v}" if is_live_m else (local_dt.strftime("%H:%M") if local_dt else "--:--"))
                    raw_entries.append({
                        "key": m_key, "comp": title, "h": h_n, "a": a_n, "time_lbl": time_lbl,
                        "pred": pred, "odds_rec": odds_rec, "h_form": h_form, "h_rest": h_rest,
                        "a_form": a_form, "a_rest": a_rest, "sources": sources,
                    })

        # Deduplicación final por clave canónica de cruce (conservando el más completo)
        dedup_entries_map: dict[str, dict] = {}
        for item in raw_entries:
            k = item["key"]
            if k not in dedup_entries_map or _entry_richness(item) > _entry_richness(dedup_entries_map[k]):
                dedup_entries_map[k] = item
        analyzed_entries = list(dedup_entries_map.values())

        for item in analyzed_entries:
            if st.button(f"{item['time_lbl']} • {item['h']} vs {item['a']}", key=f"l_{item['key']}", use_container_width=True, type="primary" if st.session_state.active_match_key == item["key"] else "secondary"):
                st.session_state.active_match_key = item["key"]
                st.rerun()

    with right_col:
        sel = next((e for e in analyzed_entries if e["key"] == st.session_state.active_match_key), None)
        if sel is None:
            st.markdown('<div class="empty-stage"><div class="empty-bolt">⚡</div><div style="font-size:15px;font-weight:700;color:#cbd5e1;">Selecciona un partido para ver análisis integral</div><div style="font-size:12px;margin-top:6px;">Local vs Visita, cuotas reales, H2H, hándicap, goles O/U y mapa de marcadores.</div></div>', unsafe_allow_html=True)
        else:
            p, o_rec = sel["pred"], sel["odds_rec"]
            st.markdown('<div class="panel-box">', unsafe_allow_html=True)
            st.markdown(render_badges(p["tags"]), unsafe_allow_html=True)
            st.markdown(f'<div style="font-size:20px;font-weight:900;color:#fff;">{html.escape(sel["h"])} vs {html.escape(sel["a"])} <span style="font-size:13px;color:#94a3b8;">({html.escape(sel["time_lbl"])})</span></div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="radiography-box">λ Local <b>{p["lam_h"]:.2f}</b> vs λ Visita <b>{p["lam_a"]:.2f}</b> · '
                f'xG Total <b>{p["exp_total"]:.2f}</b> · Córners est. <b>{p["exp_corners"]:.1f}</b> · '
                f'Tarjetas est. <b>{p["exp_cards"]:.1f}</b> · Confianza <b>{p["ratings"].confidence*100:.0f}%</b>'
                f'{(" · " + html.escape(p["ratings"].warning)) if p["ratings"].warning else ""}.</div>',
                unsafe_allow_html=True,
            )

            h_f_txt = "".join(sel["h_form"]) if sel["h_form"] else "Sin datos"
            a_f_txt = "".join(sel["a_form"]) if sel["a_form"] else "Sin datos"
            st.markdown(
                f'<div class="vs-grid">'
                f'<div class="vs-card"><div class="vs-card-title"><span>{html.escape(sel["h"])}</span><span class="vs-tag-l">LOCAL</span></div>'
                f'<div class="vs-row"><span>Gol esperado (λ)</span><strong>{p["lam_h"]:.2f}</strong></div>'
                f'<div class="vs-row"><span>Prob. ganar (1)</span><strong>{p["p_home"]*100:.1f}%</strong></div>'
                f'<div class="vs-row"><span>Hándicap {p["line_ah"]:+.1f}</span><strong>{p["p_ah_home"]*100:.1f}%</strong></div>'
                f'<div class="vs-row"><span>Córners / Tarjetas est.</span><strong>{p["corners_h"]:.1f} / {p["cards_h"]:.1f}</strong></div>'
                f'<div class="vs-row"><span>Racha / Descanso</span><strong>{h_f_txt} · {sel["h_rest"]}</strong></div></div>'
                f'<div class="vs-card"><div class="vs-card-title"><span>{html.escape(sel["a"])}</span><span class="vs-tag-v">VISITA</span></div>'
                f'<div class="vs-row"><span>Gol esperado (λ)</span><strong>{p["lam_a"]:.2f}</strong></div>'
                f'<div class="vs-row"><span>Prob. ganar (2)</span><strong>{p["p_away"]*100:.1f}%</strong></div>'
                f'<div class="vs-row"><span>Hándicap {-p["line_ah"]:+.1f}</span><strong>{p["p_ah_away"]*100:.1f}%</strong></div>'
                f'<div class="vs-row"><span>Córners / Tarjetas est.</span><strong>{p["corners_a"]:.1f} / {p["cards_a"]:.1f}</strong></div>'
                f'<div class="vs-row"><span>Racha / Descanso</span><strong>{a_f_txt} · {sel["a_rest"]}</strong></div></div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            o1, ox, o2 = p["cur_1x2"]
            c1, _, _ = p["close_1x2"]
            open_1_txt = f"{o_rec.get('open_1'):.2f}" if o_rec.get("open_1") else "—"
            close_1_txt = f"{c1:.2f}" if c1 else "—"
            cur_1x2_txt = f"{o1:.2f} / {ox:.2f} / {o2:.2f}" if p["has_real_1x2"] else "SIN CUOTA"
            nv_txt = f"{p['nv_1x2'][0]*100:.0f}% / {p['nv_1x2'][1]*100:.0f}% / {p['nv_1x2'][2]*100:.0f}%" if p["nv_1x2"] else "Sin cuota real"
            clv_txt = f"{p['clv_pct']:+.1f}%" if p["clv_pct"] is not None else "N/D"
            ev_pick_txt = f"{p['pick_ev']*100:+.1f}%" if p["pick_ev"] is not None else "N/D"

            st.markdown(
                f'<div class="odds-strip">'
                f'<div class="odds-box"><div class="odds-box-lbl">Cuota 1X2 Actual</div><div class="odds-box-val">{cur_1x2_txt}</div><div class="odds-box-sub">No-Vig: {nv_txt}</div></div>'
                f'<div class="odds-box"><div class="odds-box-lbl">Apertura 1</div><div class="odds-box-val">{open_1_txt}</div><div class="odds-box-sub">Cierre 1: {close_1_txt}</div></div>'
                f'<div class="odds-box"><div class="odds-box-lbl">CLV Pick</div><div class="odds-box-val">{clv_txt}</div><div class="odds-box-sub">Kelly 0.25x: {p["pick_stake"]:.2f}%</div></div>'
                f'<div class="odds-box"><div class="odds-box-lbl">EV Pick</div><div class="odds-box-val">{ev_pick_txt}</div><div class="odds-box-sub">Prob: {p["pick_prob"]*100:.1f}%</div></div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            q1, qx, q2, q_over, q_btts, q_save = st.columns([1, 1, 1, 1, 1, 1])
            in_1 = q1.number_input("1", min_value=0.0, value=float(o_rec.get("odds_1") or 0.0), step=0.05, key=f"q1_{sel['key']}")
            in_x = qx.number_input("X", min_value=0.0, value=float(o_rec.get("odds_x") or 0.0), step=0.05, key=f"qx_{sel['key']}")
            in_2 = q2.number_input("2", min_value=0.0, value=float(o_rec.get("odds_2") or 0.0), step=0.05, key=f"q2_{sel['key']}")
            in_o = q_over.number_input("+2.5", min_value=0.0, value=float(o_rec.get("odds_over_25") or 0.0), step=0.05, key=f"qo_{sel['key']}")
            in_b = q_btts.number_input("BTTS", min_value=0.0, value=float(o_rec.get("odds_btts") or 0.0), step=0.05, key=f"qb_{sel['key']}")
            if q_save.button("Aplicar", key=f"qs_{sel['key']}", use_container_width=True):
                st.session_state.odds_overrides[sel["key"]] = {
                    "odds_1": in_1 if in_1 > 1.0 else None, "odds_x": in_x if in_x > 1.0 else None,
                    "odds_2": in_2 if in_2 > 1.0 else None, "odds_over_25": in_o if in_o > 1.0 else None,
                    "odds_btts": in_b if in_b > 1.0 else None,
                }
                st.rerun()

            pct_h, pct_d, pct_a = p["p_home"] * 100, p["p_draw"] * 100, p["p_away"] * 100
            st.markdown(f'<div class="prob-bar"><div class="prob-seg" style="width:{max(pct_h,8):.1f}%;background:#2563eb;">1: {pct_h:.0f}%</div><div class="prob-seg" style="width:{max(pct_d,8):.1f}%;background:#475569;">X: {pct_d:.0f}%</div><div class="prob-seg" style="width:{max(pct_a,8):.1f}%;background:#ea580c;">2: {pct_a:.0f}%</div></div>', unsafe_allow_html=True)

            oc_cols = st.columns(3)
            for idx_c, c in enumerate(p["cards"]):
                with oc_cols[idx_c]:
                    is_best = idx_c == p["best_idx"]
                    nv_card_txt = f"{c['p_novig']*100:.1f}%" if c["p_novig"] else "N/D"
                    od_card_txt = f"{c['odds']:.2f}" if c["odds"] else "—"
                    ev_html = '<span class="ev-pill-na">SIN CUOTA REAL</span>' if c["ev"] is None else f'<span class="{"ev-pill-pos" if c["ev"] >= 0 else "ev-pill-neg"}">{c["ev"]*100:+.1f}%</span>'
                    st.markdown(
                        f'<div class="val-card{" best-val" if is_best else ""}">'
                        f'{"<div class=best-tag>MAYOR PROB. 1X2</div>" if is_best else ""}'
                        f'<div style="font-weight:800;font-size:14px;color:#fff;">{html.escape(c["label"])}</div>'
                        f'<div class="val-line"><span>Modelo</span><strong>{c["p_model"]*100:.1f}%</strong></div>'
                        f'<div class="val-line"><span>No-Vig</span><strong>{nv_card_txt}</strong></div>'
                        f'<div class="val-line"><span>Cuota</span><strong>{od_card_txt}</strong></div>'
                        f'<div class="val-line"><span>EV REAL</span>{ev_html}</div></div>',
                        unsafe_allow_html=True,
                    )

            h2h_sum = p["h2h_summary"]
            h2h_meta = f"Promedio goles: {h2h_sum['avg_goals']:.2f} · BTTS: {h2h_sum['btts_pct']:.0f}%" if h2h_sum["avg_goals"] is not None else "Sin cruces previos en base"
            st.markdown(f"**Historial H2H directo ({h2h_sum['n']} partidos — {h2h_meta})**")
            if p["h2h_list"]:
                rows_html = "".join(f'<div class="h2h-row"><span>{html.escape(it["date"] or "—")}</span><span><b>{html.escape(it["home"])} {it["home_goals"]} - {it["away_goals"]} {html.escape(it["away"])}</b></span></div>' for it in p["h2h_list"])
                st.markdown(f'<div class="form-card">{rows_html}</div>', unsafe_allow_html=True)
            else:
                st.caption("Sin enfrentamientos directos cargados para este cruce (usa la plantilla CSV en la barra lateral).")

            st.markdown("**Tabla multi-mercado (1X2, Hándicap, Goles O/U, BTTS, Córners/Tarjetas est.)**")
            st.markdown(render_dark_multi_table(p["multi_rows"]), unsafe_allow_html=True)

            top_txt = " · ".join(f"<b>{sc}</b> ({pr:.1f}%)" for pr, sc in p["top_scores"])
            st.markdown(f"**Marcadores exactos probables — Top 3: {top_txt}**", unsafe_allow_html=True)
            st.markdown(render_dark_heatmap(p["heat_mat"]), unsafe_allow_html=True)

            od_badge = f"Cuota {p['pick_odds']:.2f}" if p["pick_odds"] else "Sin cuota real"
            warn_html = f'<span class="warn-badge">{html.escape(p["ratings"].warning)}</span>' if p["ratings"].warning else ""
            alt_html = f" &nbsp;|&nbsp; Respaldo DO: <b>{html.escape(p['dc_alt'])}</b>" if p["dc_alt"] else ""
            st.markdown(
                f'<div class="pick-fav-box"><div class="pick-fav-top"><div><span class="pick-fav-badge">✓ PICK RECOMENDADO</span><span class="conf-badge">{html.escape(p["pick_market"])}</span>{warn_html}</div><div class="odds-chip">{od_badge}</div></div>'
                f'<div style="font-size:13px;color:#cbd5e1;">Pick: <b>{html.escape(p["pick_label"])}</b> &nbsp;|&nbsp; Prob.: <b style="color:#4ade80;">{p["pick_prob"]*100:.1f}%</b> &nbsp;|&nbsp; Stake capado: <b>{p["pick_stake"]:.2f}%</b>{alt_html}</div></div>',
                unsafe_allow_html=True,
            )
            st.caption(f"Fuentes: {', '.join(sel['sources'])}")
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown(f'<div class="featured-header"><span>⚡ PRONÓSTICOS DESTACADOS ({len(analyzed_entries)})</span><span>{chosen_date.strftime("%d/%m/%Y")}</span></div>', unsafe_allow_html=True)
        if analyzed_entries:
            f_cols = st.columns(3)
            for idx_f, item in enumerate(analyzed_entries[:6]):
                with f_cols[idx_f % 3]:
                    act = " active" if item["key"] == st.session_state.active_match_key else ""
                    st.markdown(
                        f'<div class="feat-card{act}">{render_badges(item["pred"]["tags"])}<div class="feat-league">{html.escape(item["comp"])}</div>'
                        f'<div class="feat-team"><span>{html.escape(item["h"])}</span></div><div class="feat-team"><span>{html.escape(item["a"])}</span></div>'
                        f'<div class="feat-foot"><span>{html.escape(item["pred"]["pick_label"])}</span><span>{html.escape(item["time_lbl"])}</span></div></div>',
                        unsafe_allow_html=True,
                    )
                    if st.button(f"Analizar #{idx_f+1}", key=f"f_{item['key']}", use_container_width=True):
                        st.session_state.active_match_key = item["key"]
                        st.rerun()

    st.markdown("---")
    st.subheader("📊 Auditoría Real (Solo Resultados Cerrados)")
    aud = compute_audit(evaluated_log)
    if aud["n"] > 0:
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Brier Score", f"{aud['brier']:.3f}")
        a2.metric("Acierto", f"{aud['hit_pct']:.1f}% ({aud['n']})")
        a3.metric("ROI Real", f"{aud['roi_pct']:+.1f}%" if aud["roi_pct"] is not None else "Sin cuotas")
        a4.metric("CLV Medio", f"{aud['clv_pct']:+.1f}%" if aud["clv_pct"] is not None else "N/D")
    else:
        st.caption("Sin partidos finalizados evaluados todavía.")

    if alerts_log:
        st.subheader("🔔 Alertas de Valor Real")
        for a in alerts_log[:6]:
            st.markdown(f'<div class="alert-banner">{a}</div>', unsafe_allow_html=True)

    if verified_hits:
        st.subheader("✅ Aciertos Verificados")
        h_cols = st.columns(3)
        for i, h_item in enumerate(verified_hits[:6]):
            with h_cols[i % 3]:
                od_s = f"cuota {h_item['odds']:.2f}" if h_item["odds"] else "sin cuota"
                st.markdown(
                    f'<div class="feat-card"><div class="badges-row"><span class="badge-fav">✓ ACERTADO</span></div>'
                    f'<div class="feat-league">{html.escape(h_item["comp"])}</div>'
                    f'<div class="feat-team">{html.escape(h_item["h"])} <b>{h_item["hg"]}</b></div>'
                    f'<div class="feat-team">{html.escape(h_item["a"])} <b>{h_item["ag"]}</b></div>'
                    f'<div class="feat-foot"><span>{html.escape(h_item["pick"])}</span><span>{od_s}</span></div></div>',
                    unsafe_allow_html=True,
                )


if __name__ == "__main__":
    main()
