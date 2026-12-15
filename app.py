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
    # Ligas principales
    "PL": ("INGLATERRA • PREMIER LEAGUE", "https://crests.football-data.org/770.svg"),
    "PD": ("ESPAÑA • LALIGA", "https://crests.football-data.org/760.svg"),
    "BL1": ("ALEMANIA • BUNDESLIGA", "https://crests.football-data.org/759.svg"),
    "SA": ("ITALIA • SERIE A", "https://crests.football-data.org/784.svg"),
    "FL1": ("FRANCIA • LIGUE 1", "https://crests.football-data.org/773.svg"),
    "ELC": ("INGLATERRA • CHAMPIONSHIP", "https://crests.football-data.org/770.svg"),
    "DED": ("PAÍSES BAJOS • EREDIVISIE", "https://crests.football-data.org/8601.svg"),
    "PPL": ("PORTUGAL • PRIMEIRA LIGA", "https://crests.football-data.org/765.svg"),
    "BSA": ("BRASIL • BRASILEIRÃO SÉRIE A", "https://crests.football-data.org/764.svg"),
    # Copas nacionales
    "CDR": ("ESPAÑA • COPA DEL REY", "https://crests.football-data.org/760.svg"),
    "DFB": ("ALEMANIA • DFB-POKAL", "https://crests.football-data.org/759.svg"),
    "FAC": ("INGLATERRA • FA CUP", "https://crests.football-data.org/770.svg"),
    "CIT": ("ITALIA • COPPA ITALIA", "https://crests.football-data.org/784.svg"),
    "CDF": ("FRANCIA • COUPE DE FRANCE", "https://crests.football-data.org/773.svg"),
    "TDP": ("PORTUGAL • TAÇA DE PORTUGAL", "https://crests.football-data.org/765.svg"),
    # Copas internacionales y selecciones
    "CL": ("EUROPA • CHAMPIONS LEAGUE", "https://crests.football-data.org/CL.png"),
    "CLI": ("SUDAMÉRICA • COPA LIBERTADORES", "https://crests.football-data.org/CLI.png"),
    "CS": ("SUDAMÉRICA • COPA SUDAMERICANA", "https://crests.football-data.org/CS.png"),
    "EC": ("EUROPA • EUROCOPA", "https://crests.football-data.org/EUR.svg"),
    "WC": ("INTERNACIONAL • COPA MUNDIAL", "https://crests.football-data.org/qatar.png"),
}

CUP_CODES = ["CDR", "DFB", "FAC", "CIT", "CDF", "TDP", "CL", "CLI", "CS"]
DEFAULT_LEAGUES = ["PL", "PD", "BL1", "SA", "FL1", "CL", "CDR", "DFB", "FAC"]
BASE_URL = "https://api.football-data.org/v4"


def get_default_token
