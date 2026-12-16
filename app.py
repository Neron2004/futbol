from datetime import datetime, timedelta, timezone
import hashlib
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
        margin-bottom: 6px;
    }
    .match-row.selected-card {
        border-color: #a3e635;
        background-color: #192218;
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

FD_COMPETITIONS = {
    "PL": ("INGLATERRA • PREMIER LEAGUE", "https://crests.football-data.org/770.svg"),
    "PD": ("ESPAÑA • LALIGA", "https://crests.football-data.org/760.svg"),
    "BL1": ("ALEMANIA • BUNDESLIGA", "https://crests.football-data.org/759.svg"),
    "SA": ("ITALIA • SERIE A", "https://crests.football-data.org/784.svg"),
    "FL1": ("FRANCIA • LIGUE 1", "https://crests.football-data.org/773.svg"),
    "ELC": ("INGLATERRA • CHAMPIONSHIP", "https://crests.football-data.org/770.svg"),
    "DED": ("PAÍSES BAJOS • EREDIVISIE", "https://crests.football-data.org/8601.svg"),
    "PPL": ("PORTUGAL • PRIMEIRA LIGA", "https://crests.football-data.org/765.svg"),
    "BSA": ("BRASIL • BRASILEIRÃO SÉRIE A", "https://crests.football-data.org/764.svg"),
    "CL": ("EUROPA • CHAMPIONS LEAGUE", "https://crests.football-data.org/CL.png"),
    "EC": ("EUROPA • EUROCOPA", "https://crests.football-data.org/EUR.svg"),
    "WC": ("INTERNACIONAL • COPA MUNDIAL", "https://crests.football-data.org/qatar.png"),
}

# (nombre, bandera, liga_referencia, id_thesportsdb, slug_espn)
CUP_META = {
    "CDR": ("ESPAÑA • COPA DEL REY", "https://crests.football-data.org/760.svg", "PD", "4483", "esp.copa_del_rey"),
    "FAC": ("INGLATERRA • FA CUP", "https://crests.football-data.org/770.svg", "PL", "4482", "eng.fa"),
    "EFL": ("INGLATERRA • EFL CUP", "https://crests.football-data.org/770.svg", "PL", "4570", "eng.efl_cup"),
    "DFB": ("ALEMANIA • COPA DE ALEMANIA (DFB-POKAL)", "https://crests.football-data.org/759.svg", "BL1", "4485", "ger.dfb_pokal"),
    "CIT": ("ITALIA • COPPA ITALIA", "https://crests.football-data.org/784.svg", "SA", "4502", "ita.coppa_italia"),
    "CDF": ("FRANCIA • COUPE DE FRANCE", "https://crests.football-data.org/773.svg", "FL1", "4484", "fra.coupe_de_france"),
    "KNVB": ("PAÍSES BAJOS • COPA DE PAÍSES BAJOS", "https://crests.football-data.org/8601.svg", "DED", "4511", "ned.knvb_beker"),
    "UWCL": ("EUROPA • CHAMPIONS LEAGUE FEMENINA", "https://crests.football-data.org/CL.png", "PD", "5311", "uefa.w.champions_league"),
}

ALL_COMPETITIONS = {
    **FD_COMPETITIONS,
    **{k: (v[0], v[1]) for k, v in CUP_META.items()},
}

CUP_CODES = ["CL"] + list(CUP_META.keys())
DEFAULT_LEAGUES = ["PL", "PD", "BL1", "SA", "FL1", "CL", "UWCL", "CDR", "FAC", "EFL", "DFB", "CIT", "KNVB"]

FD_BASE_URL = "https://api.football-data.org/v4"
TSDB_BASE_URL = "https://www.thesportsdb.com/api/v1/json/3"
ESPN_BASE_URL = "https://site.api.espn.com/apis/site/v2/sports/soccer"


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


@st.cache_data(ttl=600)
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
    resp = requests.get(url, headers=headers, params=params, timeout=15)
    if resp.status_code == 401:
        raise ValueError("Token de football-data.org inválido (HTTP 401).")
    if resp.status_code == 429:
        raise ValueError("Límite de 10 peticiones/minuto alcanzado. Espera 60 segundos.")
    resp.raise_for_status()
    return resp.json().get("matches", [])


@st.cache_data(ttl=900)
def fetch_free_cup_matches(cup_codes: tuple[str, ...], date_list: tuple[str, ...]) -> list[dict]:
    """Busca automáticamente partidos de copas y UWCL en ESPN y TheSportsDB sin necesidad de agregar a mano."""
    found: list[dict] = []
    seen_keys: set[str] = set()
    compact_dates = [d.replace("-", "") for d in date_list]

    for code in cup_codes:
        if code not in CUP_META:
            continue
        title, flag, _, tsdb_id, espn_slug = CUP_META[code]

        # 1) Fuente gratuita ESPN scoreboard por fecha
        for c_date in compact_dates:
            try:
                r = requests.get(f"{ESPN_BASE_URL}/{espn_slug}/scoreboard", params={"dates": c_date}, timeout=8)
                if r.status_code == 200:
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
                        h_crest = home_c.get("team", {}).get("logo", "")
                        a_crest = away_c.get("team", {}).get("logo", "")
                        utc_dt = ev.get("date", "")
                        st_name = (comp0.get("status", {}).get("type", {}).get("name") or "").upper()

                        if "IN_PROGRESS" in st_name or "HALFTIME" in st_name:
                            norm_st = "IN_PLAY"
                        elif "FINAL" in st_name or "FULL" in st_name:
                            norm_st = "FINISHED"
                        else:
                            norm_st = "TIMED"

                        key = f"{code}_{h_name.lower()}_{a_name.lower()}_{utc_dt[:10]}"
                        if key in seen_keys:
                            continue
                        seen_keys.add(key)

                        found.append(
                            {
                                "id": f"espn_{ev.get('id', key)}",
                                "utcDate": utc_dt,
                                "status": norm_st,
                                "competition": {"code": code, "name": title},
                                "area": {"flag": flag},
                                "homeTeam": {"name": h_name, "shortName": h_name, "crest": h_crest},
                                "awayTeam": {"name": a_name, "shortName": a_name, "crest": a_crest},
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

        # 2) Respaldo gratuito TheSportsDB (eventos por día y próximos de la copa)
        tsdb_urls = [f"{TSDB_BASE_URL}/eventsnextleague.php?id={tsdb_id}"] + [
            f"{TSDB_BASE_URL}/eventsday.php?d={d_iso}&l={tsdb_id}" for d_iso in date_list
        ]
        for u in tsdb_urls:
            try:
                r = requests.get(u, timeout=8)
                if r.status_code != 200:
                    continue
                for ev in r.json().get("events") or []:
                    d_ev = ev.get("dateEvent", "")
                    t_ev = (ev.get("strTime") or "14:00:00")[:8]
                    if not d_ev:
                        continue
                    h_name = ev.get("strHomeTeam") or "Local"
                    a_name = ev.get("strAwayTeam") or "Visita"
                    key = f"{code}_{h_name.lower()}_{a_name.lower()}_{d_ev}"
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)

                    st_raw = (ev.get("strStatus") or "").upper()
                    if any(x in st_raw for x in ("1H", "2H", "HT", "LIVE", "IN PLAY")):
                        norm_st = "IN_PLAY"
                    elif any(x in st_raw for x in ("FT", "AET", "PEN", "FINISHED")):
                        norm_st = "FINISHED"
                    else:
                        norm_st = "TIMED"

                    hg = ev.get("intHomeScore")
                    ag = ev.get("intAwayScore")
                    found.append(
                        {
                            "id": f"tsdb_{ev.get('idEvent', key)}",
                            "utcDate": f"{d_ev}T{t_ev}Z",
                            "status": norm_st,
                            "competition": {"code": code, "name": title},
                            "area": {"flag": flag},
                            "homeTeam": {
                                "name": h_name,
                                "shortName": h_name,
                                "crest": ev.get("strHomeTeamBadge") or "",
                            },
                            "awayTeam": {
                                "name": a_name,
                                "shortName": a_name,
                                "crest": ev.get("strAwayTeamBadge") or "",
                            },
                            "score": {
                                "fullTime": {
                                    "home": int(hg) if hg is not None and str(hg).isdigit() else 0,
                                    "away": int(ag) if ag is not None and str(ag).isdigit() else 0,
                                }
                            },
                        }
                    )
            except Exception:
                pass

    return found


@st.cache_data(ttl=1800)
def fetch_finished_by_comp(comp_code: str, token: str) -> pd.DataFrame:
    target_code = CUP_META[comp_code][2] if comp_code in CUP_META else comp_code
    if target_code not in FD_COMPETITIONS or not token or not token.strip():
        return pd.DataFrame()

    headers = {"X-Auth-Token": token.strip()}
    url = f"{FD_BASE_URL}/competitions/{target_code}/matches"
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


def match_team_rows(df: pd.DataFrame, col: str, team_name: str) -> pd.DataFrame:
    exact = df[df[col] == team_name]
    if not exact.empty:
        return exact
    token_word = team_name.lower().replace("fc", "").replace("cf", "").replace("fem.", "").strip()
    if len(token_word) >= 4:
        return df[df[col].str.lower().str.contains(token_word, regex=False, na=False)]
    return exact


def team_profile(team_name: str) -> tuple[float, float, float, float]:
    norm = team_name.lower().strip()
    digest = hashlib.md5(norm.encode("utf-8")).digest()
    u1 = digest[0] / 255.0
    u2 = digest[1] / 255.0
    u3 = digest
