from datetime import datetime, timedelta, timezone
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

# --- ESTILO CSS TIPO APP MÓVIL DEPORTIVA (DARK + LIME) ---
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
    .matches-container {
        background-color: #161c1f;
        border-radius: 16px;
        padding: 4px 14px;
        border: 1px solid #20282d;
        margin-bottom: 16px;
    }
    .match-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 14px 0;
        border-bottom: 1px solid #222a2f;
    }
    .match-row:last-child {
        border-bottom: none;
    }
    .match-left {
        display: flex;
        align-items: center;
        gap: 12px;
        flex: 1;
        min-width: 0;
    }
    .match-star {
        color: #64748b;
        font-size: 15px;
    }
    .match-time {
        font-size: 13px;
        font-weight: 600;
        color: #cbd5e1;
        min-width: 44px;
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
        min-width: 96px;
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
    /* Botones de fecha estilo píldora */
    div[data-testid="stHorizontalBlock"] button {
        border-radius: 12px !important;
        font-weight: 700 !important;
        font-size: 12px !important;
        border: 1px solid #263036 !important;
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
    "CL": ("EUROPA • CHAMPIONS LEAGUE", "https://crests.football-data.org/CL.png"),
    "EC": ("EUROPA • EUROCOPA", "https://crests.football-data.org/EUR.svg"),
    "WC": ("INTERNACIONAL • COPA MUNDIAL", "https://crests.football-data.org/qatar.png"),
}

BASE_URL = "https://api.football-data.org/v4"


def get_default_token() -> str:
    try:
        return st.secrets.get("FOOTBALL_DATA_API_KEY", "")
    except Exception:
        return ""


@st.cache_data(ttl=1800)
def fetch_matches_window(token: str, date_from: str, date_to: str) -> list[dict]:
    """Obtiene partidos de todas las ligas gratuitas en una ventana de fechas (1 sola petición)."""
    headers = {"X-Auth-Token": token.strip()}
    url = f"{BASE_URL}/matches"
    params = {
        "dateFrom": date_from,
        "dateTo": date_to,
        "competitions": ",".join(COMPETITIONS.keys()),
    }
    resp = requests.get(url, headers=headers, params=params, timeout=15)
    if resp.status_code == 401:
        raise ValueError("Token inválido (HTTP 401).")
    if resp.status_code == 429:
        raise ValueError("Límite de 10 peticiones/minuto alcanzado. Espera 60 segundos.")
    resp.raise_for_status()
    return resp.json().get("matches", [])


@st.cache_data(ttl=3600)
def fetch_finished_by_comp(comp_code: str, token: str) -> pd.DataFrame:
    """Descarga resultados finalizados de una liga para entrenar las tasas de Poisson."""
    headers = {"X-Auth-Token": token.strip()}
    url = f"{BASE_URL}/competitions/{comp_code}/matches"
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
            rows.append({"home": hn, "away": an, "home_goals": int(hg), "away_goals": int(ag)})
    return pd.DataFrame(rows)


def best_poisson_pick(df: pd.DataFrame, home_team: str, away_team: str, max_goals: int = 6):
    """Calcula probabilidades de Poisson y elige el mercado con mejor confianza (72%–88%)."""
    if df.empty:
        lam_h, lam_a = 1.35, 1.15
    else:
        avg_h = max(0.2, df["home_goals"].mean())
        avg_a = max(0.2, df["away_goals"].mean())
        hg = df[df["home"] == home_team]
        ag = df[df["away"] == away_team]

        h_att = (hg["home_goals"].mean() / avg_h) if not hg.empty else 1.0
        h_def = (hg["away_goals"].mean() / avg_a) if not hg.empty else 1.0
        a_att = (ag["away_goals"].mean() / avg_a) if not ag.empty else 1.0
        a_def = (ag["home_goals"].mean() / avg_h) if not ag.empty else 1.0

        lam_h = float(np.clip(h_att * a_def * avg_h, 0.25, 4.0))
        lam_a = float(np.clip(a_att * h_def * avg_a, 0.25, 4.0))

    r = np.arange(0, max_goals + 1)
    mat = np.outer(poisson.pmf(r, lam_h), poisson.pmf(r, lam_a))
    mat /= mat.sum()

    p_home = float(np.tril(mat, -1).sum())
    p_draw = float(np.trace(mat))
    p_away = float(np.triu(mat, 1).sum())

    # Probabilidades totales de goles
    tot_goals = np.add.outer(r, r)
    p_over_15 = float(mat[tot_goals > 1.5].sum())
    p_under_35 = float(mat[tot_goals < 3.5].sum())
    p_under_45 = float(mat[tot_goals < 4.5].sum())

    markets = {
        "1X": p_home + p_draw,
        "X2": p_away + p_draw,
        "12": p_home + p_away,
        "MÁS 1.5": p_over_15,
        "MENOS 3.5": p_under_35,
        "MENOS 4.5": p_under_45,
    }

    # Elegir mercado principal equilibrado entre 72% y 88% (similar a las cuotas 1.15 - 1.38)
    candidates = {k: v for k, v in markets.items() if 0.72 <= v <= 0.88}
    if candidates:
        best_mkt = max(candidates, key=candidates.get)
    else:
        best_mkt = min(markets, key=lambda k: abs(markets[k] - 0.78))

    prob = float(np.clip(markets[best_mkt], 0.52, 0.92))
    fair_odds = 1.0 / prob

    if prob >= 0.83:
        stars = 5
    elif prob >= 0.75:
        stars = 4
    elif prob >= 0.67:
        stars = 3
    else:
        stars = 2

    return {
        "market": best_mkt,
        "odds": fair_odds,
        "prob": prob,
        "stars": stars,
        "lam_h": lam_h,
        "lam_a": lam_a,
        "matrix": mat,
    }


# --- BARRA LATERAL ---
with st.sidebar:
    st.header("Configuración")
    api_token = st.text_input(
        "API Token (football-data.org)",
        value=get_default_token(),
        type="password",
    )
    selected_leagues = st.multiselect(
        "Filtrar ligas",
        options=list(COMPETITIONS.keys()),
        default=["PL", "PD", "BL1", "SA", "FL1", "CL"],
        format_func=lambda c: COMPETITIONS[c][0],
    )

# --- ENCABEZADO SUPERIOR ESTILO BULLET ---
st.markdown(
    """
    <div class="bullet-header">
        <div class="bullet-title">☰ &nbsp; BULLET</div>
        <div class="bullet-badge-sub">POISSON AI • 12 LIGAS</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not api_token:
    st.warning("Configura tu API Token en Secrets o ingrésalo en la barra lateral.")
    st.stop()

# --- SELECTOR DE DÍAS (AYER, HOY, MAÑANA, +2, +3) ---
DAYS_ES = ["LUN", "MAR", "MIÉ", "JUE", "VIE", "SÁB", "DOM"]
today_utc = datetime.now(timezone.utc).date()
date_options = [today_utc + timedelta(days=offset) for offset in (-1, 0, 1, 2, 3)]

if "selected_day_idx" not in st.session_state:
    st.session_state.selected_day_idx = 1  # HOY por defecto
if "only_live" not in st.session_state:
    st.session_state.only_live = False

cols_days = st.columns(5)
for idx, d in enumerate(date_options):
    label = "HOY" if d == today_utc else f"{DAYS_ES[d.weekday()]} {d.day}"
    btn_type = "primary" if (st.session_state.selected_day_idx == idx and not st.session_state.only_live) else "secondary"
    if cols_days[idx].button(label, key=f"day_{idx}", use_container_width=True, type=btn_type):
        st.session_state.selected_day_idx = idx
        st.session_state.only_live = False
        st.rerun()

# Descargar partidos de toda la ventana de 5 días en 1 sola llamada
try:
    all_matches = fetch_matches_window(
        api_token,
        date_options[0].isoformat(),
        date_options[-1].isoformat(),
    )
except Exception as exc:
    st.error(f"Error al cargar partidos: {exc}")
    st.stop()

live_matches = [m for m in all_matches if m.get("status") in ("IN_PLAY", "PAUSED")]

col_live, _ = st.columns([1.4, 3.6])
with col_live:
    live_label = f"🟠 LIVE {len(live_matches)}"
    if st.button(
        live_label,
        use_container_width=True,
        type="primary" if st.session_state.only_live else "secondary",
    ):
        st.session_state.only_live = not st.session_state.only_live
        st.rerun()

# Filtrar por día o LIVE y por ligas elegidas
chosen_date = date_options[st.session_state.selected_day_idx].isoformat()
filtered = []
for m in all_matches:
    comp_code = m.get("competition", {}).get("code")
    if selected_leagues and comp_code not in selected_leagues:
        continue
    if st.session_state.only_live:
        if m.get("status") in ("IN_PLAY", "PAUSED"):
            filtered.append(m)
    else:
        if m.get("utcDate", "").startswith(chosen_date):
            filtered.append(m)

if not filtered:
    st.info("No hay partidos programados para este filtro/fecha. Prueba otro día arriba o activa más ligas en la barra lateral.")
    st.stop()

# Agrupar partidos por competición
grouped: dict[str, list[dict]] = {}
for m in filtered:
    code = m.get("competition", {}).get("code", "OTHER")
    grouped.setdefault(code, []).append(m)

match_details_map = {}

for comp_code, matches_list in grouped.items():
    comp_title, default_flag = COMPETITIONS.get(
        comp_code, (matches_list[0].get("competition", {}).get("name", comp_code), "")
    )
    flag_url = matches_list[0].get("area", {}).get("flag") or default_flag

    st.markdown(
        f"""
        <div class="league-header">
            <img src="{flag_url}" class="league-flag" onerror="this.style.display='none'"/>
            <span>{comp_title}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    df_hist = fetch_finished_by_comp(comp_code, api_token)
    cards_html = ['<div class="matches-container">']

    for m in matches_list:
        home_obj = m.get("homeTeam", {})
        away_obj = m.get("awayTeam", {})
        home_name = home_obj.get("shortName") or home_obj.get("name", "Local")
        away_name = away_obj.get("shortName") or away_obj.get("name", "Visita")
        home_full = home_obj.get("name", home_name)
        away_full = away_obj.get("name", away_name)
        home_crest = home_obj.get("crest", "")
        away_crest = away_obj.get("crest", "")

        status = m.get("status")
        utc_str = m.get("utcDate", "")
        time_display = utc_str[11:16] if len(utc_str) >= 16 else "--:--"
        time_class = "match-time live" if status in ("IN_PLAY", "PAUSED") else "match-time"
        if status in ("IN_PLAY", "PAUSED"):
            score = m.get("score", {}).get("fullTime", {})
            time_display = f"{score.get('home', 0)}-{score.get('away', 0)}"

        pick = best_poisson_pick(df_hist, home_full, away_full)
        match_label = f"{home_name} vs {away_name} ({comp_title})"
        match_details_map[match_label] = (home_name, away_name, pick)

        filled_stars = "★" * pick["stars"]
        empty_stars = "★" * (5 - pick["stars"])

        cards_html.append(
            f"""
            <div class="match-row">
                <div class="match-left">
                    <span class="match-star">☆</span>
                    <span class="{time_class}">{time_display}</span>
                    <div class="teams-col">
                        <div class="team-line">
                            <img src="{home_crest}" class="team-crest" onerror="this.style.display='none'"/>
                            <span>{home_name}</span>
                        </div>
                        <div class="team-line">
                            <img src="{away_crest}" class="team-crest" onerror="this.style.display='none'"/>
                            <span>{away_name}</span>
                        </div>
                    </div>
                </div>
                <div class="match-right">
                    <div class="stars-row">{filled_stars}<span class="stars-dim">{empty_stars}</span></div>
                    <div class="pick-box">
                        <div class="pick-market">{pick["market"]}</div>
                        <div class="pick-odds">{pick["odds"]:.2f}</div>
                        <div class="pick-prob">{pick["prob"] * 100:.0f}%</div>
                    </div>
                </div>
            </div>
            """
        )

    cards_html.append("</div>")
    st.markdown("".join(cards_html), unsafe_allow_html=True)

# --- DETALLE DE MATRIZ POISSON PARA CUALQUIER PARTIDO LISTADO ---
with st.expander("📊 Ver matriz de marcadores exactos de un partido"):
    selected_detail = st.selectbox("Selecciona un encuentro", list(match_details_map.keys()))
    h_n, a_n, info = match_details_map[selected_detail]
    st.caption(f"Goles esperados (λ): {h_n} = {info['lam_h']:.2f} | {a_n} = {info['lam_a']:.2f}")
    mat_pct = np.round(info["matrix"] * 100, 1)
    df_mat = pd.DataFrame(
        mat_pct,
        index=[f"{h_n} {i}" for i in range(mat_pct.shape[0])],
        columns=[f"{a_n} {j}" for j in range(mat_pct.shape[1])],
    )
    st.dataframe(df_mat, use_container_width=True)
