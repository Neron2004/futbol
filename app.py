import numpy as np
import pandas as pd
import requests
import streamlit as st
from scipy.stats import poisson

st.set_page_config(page_title="Pronósticos de Fútbol (Poisson)", layout="wide")
st.title("⚽ Pronósticos de Fútbol — Modelo de Poisson")
st.caption("Datos de football-data.org (plan gratuito)")

BASE_URL = "https://api.football-data.org/v4"

LIGAS = {
    "Premier League (Inglaterra)": "PL",
    "La Liga (España)": "PD",
    "Bundesliga (Alemania)": "BL1",
    "Serie A (Italia)": "SA",
    "Ligue 1 (Francia)": "FL1",
    "Eredivisie (Países Bajos)": "DED",
    "Primeira Liga (Portugal)": "PPL",
}


@st.cache_data(ttl=1800)
def obtener_partidos_finalizados(codigo_liga: str, api_key: str) -> pd.DataFrame:
  headers = {"X-Auth-Token": api_key.strip()}
  url = f"{BASE_URL}/competitions/{codigo_liga}/matches"
  resp = requests.get(
      url, headers=headers, params={"status": "FINISHED"}, timeout=15
  )
  resp.raise_for_status()
  matches = resp.json().get("matches", [])

  filas = []
  for m in matches:
    ft = m.get("score", {}).get("fullTime", {})
    g_local = ft.get("home")
    g_visita = ft.get("away")
    local = m.get("homeTeam", {}).get("name")
    visita = m.get("awayTeam", {}).get("name")
    if local and visita and g_local is not None and g_visita is not None:
      filas.append({
          "local": local,
          "visita": visita,
          "goles_local": int(g_local),
          "goles_visita": int(g_visita),
      })
  return pd.DataFrame(filas)


def calcular_metricas_equipos(df: pd.DataFrame):
  prom_local = max(float(df["goles_local"].mean()), 0.2)
  prom_visita = max(float(df["goles_visita"].mean()), 0.2)

  ataque_local = df.groupby("local")["goles_local"].mean() / prom_local
  defensa_local = df.groupby("local")["goles_visita"].mean() / prom_visita

  ataque_visita = df.groupby("visita")["goles_visita"].mean() / prom_visita
  defensa_visita = df.groupby("visita")["goles_local"].mean() / prom_local

  equipos = sorted(set(df["local"]).union(set(df["visita"])))
  return {
      "equipos": equipos,
      "prom_local": prom_local,
      "prom_visita": prom_visita,
      "ataque_local": ataque_local,
      "defensa_local": defensa_local,
      "ataque_visita": ataque_visita,
      "defensa_visita": defensa_visita,
  }


def simular_partido(local: str, visita: str, m: dict, max_goles: int = 5):
  att_h = float(m["ataque_local"].get(local, 1.0))
  def_a = float(m["defensa_visita"].get(visita, 1.0))
  lambda_local = float(np.clip(att_h * def_a * m["prom_local"], 0.15, 6.0))

  att_a = float(m["ataque_visita"].get(visita, 1.0))
  def_h = float(m["defensa_local"].get(local, 1.0))
  lambda_visita = float(np.clip(att_a * def_h * m["prom_visita"], 0.15, 6.0))

  rango = np.arange(0, max_goles + 1)
  prob_h = poisson.pmf(rango, lambda_local)
  prob_a = poisson.pmf(rango, lambda_visita)
  matriz = np.outer(prob_h, prob_a)

  prob_1 = float(np.tril(matriz, -1).sum())
  prob_x = float(np.trace(matriz))
  prob_2 = float(np.triu(matriz, 1).sum())

  total = prob_1 + prob_x + prob_2
  if total > 0:
    matriz_norm = matriz / total
    prob_1 /= total
    prob_x /= total
    prob_2 /= total
  else:
    matriz_norm = matriz

  df_marcadores = pd.DataFrame(
      matriz_norm * 100,
      index=[f"{local} {g}" for g in rango],
      columns=[f"{visita} {g}" for g in rango],
  ).round(1)

  idx_max = np.unravel_index(np.argmax(matriz_norm), matriz_norm.shape)
  marcador_top = f"{idx_max[0]} - {idx_max[1]}"
  prob_marcador_top = float(matriz_norm[idx_max])

  return {
      "lambda_local": lambda_local,
      "lambda_visita": lambda_visita,
      "1": prob_1,
      "X": prob_x,
      "2": prob_2,
      "marcador_top": marcador_top,
      "prob_marcador_top": prob_marcador_top,
      "tabla_marcadores": df_marcadores,
  }


# --- Interfaz ---
with st.sidebar:
  st.header("Configuración")
  token_secreto = st.secrets.get("FOOTBALL_DATA_API_KEY", "")
  api_key = st.text_input(
      "API Token (football-data.org)",
      value=token_secreto,
      type="password",
  )
  liga_nombre = st.selectbox("Liga", list(LIGAS.keys()))
  max_goles = st.slider("Goles máx. por equipo", 3, 7, 5)

if not api_key:
  st.info(
      "Regístrate gratis en football-data.org, obtén tu token y pégalo en"
      " `.streamlit/secrets.toml` o en la barra lateral."
  )
  st.stop()

try:
  df_partidos = obtener_partidos_finalizados(LIGAS[liga_nombre], api_key)
except requests.HTTPError as e:
  st.error(
      f"Error HTTP {e.response.status_code} al consultar la API. Revisa tu"
      " token o espera 1 minuto si superaste 10 peticiones/min."
  )
  st.stop()
except Exception as e:
  st.error(f"Error al obtener datos: {e}")
  st.stop()

if df_partidos.empty:
  st.warning("No hay partidos finalizados para esta liga todavía.")
  st.stop()

metricas = calcular_metricas_equipos(df_partidos)
equipos = metricas["equipos"]

col1, col2 = st.columns(2)
with col1:
  equipo_local = st.selectbox("Equipo Local", equipos, index=0)
with col2:
  visitantes = [eq for eq in equipos if eq != equipo_local]
  equipo_visita = st.selectbox("Equipo Visitante", visitantes, index=0)

res = simular_partido(equipo_local, equipo_visita, metricas, max_goles=max_goles)

st.divider()
m1, m2, m3, m4 = st.columns(4)
m1.metric(f"Local ({equipo_local})", f"{res['1'] * 100:.1f}%")
m2.metric("Empate (X)", f"{res['X'] * 100:.1f}%")
m3.metric(f"Visita ({equipo_visita})", f"{res['2'] * 100:.1f}%")
m4.metric(
    "Marcador más probable",
    res["marcador_top"],
    f"{res['prob_marcador_top'] * 100:.1f}%",
)

st.write(
    f"**Goles esperados ($\lambda$):** {equipo_local} ="
    f" **{res['lambda_local']:.2f}** | {equipo_visita} ="
    f" **{res['lambda_visita']:.2f}**"
)

st.subheader("Probabilidad de marcadores exactos (%)")
st.dataframe(res["tabla_marcadores"], use_container_width=True)

with st.expander("Ver partidos finalizados utilizados"):
  st.dataframe(df_partidos.tail(15), use_container_width=True)
