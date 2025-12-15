import streamlit as st
import pandas as pd
import numpy as np
import altair as alt

# =======================================
# CONFIGURACIÓN BÁSICA DE LA PÁGINA
# =======================================

st.set_page_config(
    page_title="European Football Dashboard",
    page_icon="⚽",
    layout="wide",
)

st.title("⚽ European Football Dashboard")
st.caption("LaLiga · Premier League · Serie A · Bundesliga · Ligue 1 — 2021-2022 · 2022-2023 · 2023-2024")


# =======================================
# CARGA Y PREPARACIÓN DE DATOS
# =======================================

@st.cache_data
def load_data():
    matches = pd.read_csv("data/matches.csv")
    scores = pd.read_csv("data/scores.csv")
    teams = pd.read_csv("data/teams.csv")
    leagues = pd.read_csv("data/leagues.csv")
    seasons = pd.read_csv("data/seasons.csv")

    # Merge matches + scores
    df = matches.merge(scores, on="match_id", how="left")

    # Renombrar 'year' de seasons a 'season_name'
    if "year" in seasons.columns:
        seasons = seasons.rename(columns={"year": "season_name"})

    # Añadir temporada
    df = df.merge(
        seasons[["season_id", "season_name", "league_id"]],
        on=["season_id", "league_id"],
        how="left",
    )

    # Añadir info de ligas
    df = df.merge(
        leagues[["league_id", "name"]],
        on="league_id",
        how="left",
    )
    df = df.rename(columns={"name": "league_name"})

    # Añadir nombres de equipos
    # teams: team_id, name, league_id, ...
    teams_small = teams[["team_id", "name", "league_id"]].rename(columns={"name": "team_name"})

    df = df.merge(
        teams_small.add_prefix("home_"),
        left_on=["home_team_id", "league_id"],
        right_on=["home_team_id", "home_league_id"],
        how="left",
    )
    df = df.merge(
        teams_small.add_prefix("away_"),
        left_on=["away_team_id", "league_id"],
        right_on=["away_team_id", "away_league_id"],
        how="left",
    )

    df = df.rename(
        columns={
            "home_team_name": "home_team",
            "away_team_name": "away_team",
        }
    )

    # Fechas y columnas derivadas
    df["date"] = pd.to_datetime(df["utc_date"])
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["month_name"] = df["date"].dt.month_name()
    df["total_goals"] = df["full_time_home"] + df["full_time_away"]

    # Resultado en formato H / D / A por si lo necesitas
    df["result"] = df["winner"].map(
        {"HOME_TEAM": "H", "AWAY_TEAM": "A", "DRAW": "D"}
    )

    # Orden de meses tipo temporada europea (Agosto–Mayo)
    month_order = [
        "August", "September", "October", "November", "December",
        "January", "February", "March", "April", "May", "June"
    ]
    df["month_name"] = pd.Categorical(df["month_name"], categories=month_order, ordered=True)

    return df


df = load_data()

# =======================================
# FUNCIÓN AUXILIAR: CLASIFICACIÓN LIGA
# =======================================

def compute_league_table(df_league: pd.DataFrame) -> pd.DataFrame:
    """
    Recibe un DataFrame filtrado por (season_name, league_name)
    y devuelve la clasificación completa de la liga:
    equipo, partidos, puntos, GF, GC, DG, victorias, empates, derrotas.
    """

    # Quitamos partidos sin marcador, por si acaso
    df_league = df_league.dropna(subset=["full_time_home", "full_time_away"]).copy()

    # Filas como local
    home_rows = df_league[["match_id", "home_team", "full_time_home", "full_time_away", "winner"]].copy()
    home_rows.rename(
        columns={
            "home_team": "team",
            "full_time_home": "gf",
            "full_time_away": "ga",
        },
        inplace=True,
    )
    home_rows["win"] = (home_rows["winner"] == "HOME_TEAM").astype(int)
    home_rows["draw"] = (home_rows["winner"] == "DRAW").astype(int)
    home_rows["loss"] = (home_rows["winner"] == "AWAY_TEAM").astype(int)
    home_rows["points"] = home_rows["win"] * 3 + home_rows["draw"] * 1

    # Filas como visitante
    away_rows = df_league[["match_id", "away_team", "full_time_home", "full_time_away", "winner"]].copy()
    away_rows.rename(
        columns={
            "away_team": "team",
            "full_time_away": "gf",
            "full_time_home": "ga",
        },
        inplace=True,
    )
    away_rows["win"] = (away_rows["winner"] == "AWAY_TEAM").astype(int)
    away_rows["draw"] = (away_rows["winner"] == "DRAW").astype(int)
    away_rows["loss"] = (away_rows["winner"] == "HOME_TEAM").astype(int)
    away_rows["points"] = away_rows["win"] * 3 + away_rows["draw"] * 1

    # Unimos local + visitante
    table_rows = pd.concat([home_rows, away_rows], ignore_index=True)

    # Agrupamos por equipo
    table = (
        table_rows
        .groupby("team", as_index=False)
        .agg(
            matches=("match_id", "count"),
            wins=("win", "sum"),
            draws=("draw", "sum"),
            losses=("loss", "sum"),
            gf=("gf", "sum"),
            ga=("ga", "sum"),
            points=("points", "sum"),
        )
    )

    table["gd"] = table["gf"] - table["ga"]  # diferencia de goles

    # Orden típica de clasificación: puntos, DG, GF
    table = table.sort_values(
        by=["points", "gd", "gf"],
        ascending=[False, False, False]
    ).reset_index(drop=True)

    # Añadimos posición
    table.insert(0, "position", table.index + 1)

    return table


# =======================================
# SIDEBAR: FILTROS GLOBALES
# =======================================

st.sidebar.header("Filtros")

# Temporadas disponibles
season_options = sorted(df["season_name"].dropna().unique().tolist())
selected_seasons = st.sidebar.multiselect(
    "Temporadas",
    options=season_options,
    default=season_options,
)

# Ligas disponibles
league_options = sorted(df["league_name"].dropna().unique().tolist())
selected_leagues = st.sidebar.multiselect(
    "Ligas",
    options=league_options,
    default=league_options,
)

# Filtro principal
filtered_df = df[
    df["season_name"].isin(selected_seasons)
    & df["league_name"].isin(selected_leagues)
].copy()

if filtered_df.empty:
    st.error("No hay datos para los filtros seleccionados. Ajusta las temporadas o ligas en la barra lateral.")
    st.stop()

# =======================================
# DEFINICIÓN DE TABS
# =======================================

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "🏠 Home",
    "📊 Resumen de Temporada",
    "🔥 Goals by Month",
    "🟦 Ventaja de casa",
    "💡 Insights",
    "🏋️ Strength Analysis",
    "🏆 Campeones y Descensos",
])

# =====================================================
# 🏠 TAB 1 — HOME
# =====================================================

with tab1:
    st.header("🏠 Home")

    st.write("""
    Bienvenido al tablero interactivo de fútbol europeo.  
    Usa los filtros de la izquierda para seleccionar **temporadas** y **ligas**,
    y explora el resto de pestañas para analizar:
    
    - Evolución de los goles por mes
    - Ventaja de jugar en casa
    - Insights generales
    - Fortaleza de los equipos
    - (Próximamente) Campeones y equipos descendidos
    """)

    # Pequeño resumen global de lo filtrado
    total_matches = len(filtered_df)
    total_goals = int(filtered_df["total_goals"].sum())
    goals_per_match = round(total_goals / total_matches, 2)

    home_wins = (filtered_df["winner"] == "HOME_TEAM").sum()
    away_wins = (filtered_df["winner"] == "AWAY_TEAM").sum()
    draws = (filtered_df["winner"] == "DRAW").sum()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Partidos filtrados", total_matches)
    col2.metric("Goles totales", total_goals)
    col3.metric("Goles por partido", goals_per_match)
    col4.metric("Temporadas activas", len(selected_seasons))


# =====================================================
# 📊 TAB 2 — RESUMEN DE TEMPORADA
# =====================================================

with tab2:
    st.header("📊 Resumen de Temporada")

    # Selector de UNA temporada concreta para el resumen
    season_selected = st.selectbox(
        "Selecciona una temporada para el resumen:",
        options=season_options,
        index=season_options.index(selected_seasons[0]) if selected_seasons else 0,
    )

    df_season = df[df["season_name"] == season_selected].copy()

    st.subheader(f"Resumen general — {season_selected}")

    # =============== KPIs ===================

    total_matches_s = len(df_season)
    total_goals_s = int(df_season["total_goals"].sum())
    goals_per_match_s = round(total_goals_s / total_matches_s, 2)

    home_wins_s = (df_season["winner"] == "HOME_TEAM").sum()
    away_wins_s = (df_season["winner"] == "AWAY_TEAM").sum()
    draws_s = (df_season["winner"] == "DRAW").sum()

    pct_home_s = round(home_wins_s / total_matches_s * 100, 1)
    pct_away_s = round(away_wins_s / total_matches_s * 100, 1)
    pct_draws_s = round(draws_s / total_matches_s * 100, 1)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("📌 Partidos totales", total_matches_s)
        st.metric("⚽ Goles totales", total_goals_s)
    with c2:
        st.metric("⚽ Goles por partido", goals_per_match_s)
        st.metric("🏠 % Victorias local", f"{pct_home_s}%")
    with c3:
        st.metric("🚶‍♂️ % Empates", f"{pct_draws_s}%")
        st.metric("🛫 % Victorias visitante", f"{pct_away_s}%")

    st.markdown("---")

    # ============================
    # 📊 Partidos por liga
    # ============================

    st.subheader("📈 Partidos por liga")

    matches_by_league = (
        df_season.groupby("league_name")
        .size()
        .reset_index(name="matches")
    )

    chart_matches = (
        alt.Chart(matches_by_league)
        .mark_bar()
        .encode(
            x=alt.X("league_name:N", title="Liga"),
            y=alt.Y("matches:Q", title="Partidos"),
            color="league_name:N",
            tooltip=["league_name", "matches"],
        )
    )

    st.altair_chart(chart_matches, use_container_width=True)

    # ============================
    # ⚽ Goles por liga
    # ============================

    st.subheader("⚽ Goles totales por liga")

    goals_by_league = (
        df_season.groupby("league_name")["total_goals"]
        .sum()
        .reset_index(name="goals")
    )

    chart_goals = (
        alt.Chart(goals_by_league)
        .mark_bar()
        .encode(
            x="league_name:N",
            y="goals:Q",
            color="league_name:N",
            tooltip=["league_name", "goals"],
        )
    )

    st.altair_chart(chart_goals, use_container_width=True)

    # ============================
    # ⚽ Media de goles por liga (versión barras)
    # ============================

    st.subheader("📉 Media de goles por partido por liga")

    gpm_by_league = (
        df_season.groupby("league_name")["total_goals"]
        .mean()
        .reset_index(name="goals_per_match")
    )

    base_gpm = (
        alt.Chart(gpm_by_league)
        .encode(
            x=alt.X("league_name:N", title="Liga"),
            y=alt.Y("goals_per_match:Q", title="Goles por partido"),
            tooltip=[
                "league_name",
                alt.Tooltip("goals_per_match:Q", title="Goles/partido", format=".2f"),
            ],
        )
    )

    bars_gpm = base_gpm.mark_bar()
    text_gpm = base_gpm.mark_text(dy=-5).encode(
        text=alt.Text("goals_per_match:Q", format=".2f")
    )

    chart_gpm = (bars_gpm + text_gpm).properties(width=600, height=350)

    st.altair_chart(chart_gpm, use_container_width=True)

    st.caption("Cada barra muestra la media de goles por partido en cada liga para la temporada seleccionada.")

           # ============================
    # 📊 Distribución de resultados por liga (en %)
    # ============================

    st.subheader("📊 Distribución de resultados por liga")

    results_distribution = (
        df_season.groupby(["league_name", "winner"])
        .size()
        .reset_index(name="count")
    )

    # Mapear a etiquetas legibles
    results_distribution["resultado"] = results_distribution["winner"].map(
        {
            "HOME_TEAM": "Victoria local",
            "AWAY_TEAM": "Victoria visitante",
            "DRAW": "Empate",
        }
    )

    # Total por liga
    results_distribution["total_liga"] = results_distribution.groupby("league_name")["count"].transform("sum")
    results_distribution["pct"] = results_distribution["count"] / results_distribution["total_liga"] * 100

    chart_results = (
        alt.Chart(results_distribution)
        .mark_bar()
        .encode(
            x=alt.X("league_name:N", title="Liga"),
            y=alt.Y("pct:Q", title="% de partidos"),
            color=alt.Color("resultado:N", title="Resultado"),
            tooltip=[
                "league_name",
                "resultado",
                alt.Tooltip("pct:Q", title="% de partidos", format=".1f"),
                "count",
                "total_liga",
            ],
        )
    )

    st.altair_chart(chart_results, use_container_width=True)

    st.caption(
        "Cada barra apilada muestra cómo se reparten las victorias locales, empates y victorias visitantes "
        "en cada liga (en porcentaje sobre el total de partidos de esa liga)."
    )

    # ============================
    # 🏆 Ranking ofensivo por liga
    # ============================

    st.subheader("🏆 Top 10 equipos más goleadores")

    # Construimos tabla de goles por equipo (suma como local + como visitante)
    goals_by_team_home = (
        df_season.groupby("home_team")["full_time_home"]
        .sum()
        .reset_index()
        .rename(columns={"home_team": "team_name", "full_time_home": "goals_home"})
    )
    goals_by_team_away = (
        df_season.groupby("away_team")["full_time_away"]
        .sum()
        .reset_index()
        .rename(columns={"away_team": "team_name", "full_time_away": "goals_away"})
    )

    goals_by_team = goals_by_team_home.merge(
        goals_by_team_away,
        on="team_name",
        how="outer",
    ).fillna(0.0)

    goals_by_team["goals"] = goals_by_team["goals_home"] + goals_by_team["goals_away"]

    top_attack = (
        goals_by_team.sort_values("goals", ascending=False)
        .head(10)
    )

    chart_attack = (
        alt.Chart(top_attack)
        .mark_bar()
        .encode(
            x="goals:Q",
            y=alt.Y("team_name:N", sort="-x"),
            color="team_name:N",
            tooltip=["team_name", "goals"],
        )
    )

    st.altair_chart(chart_attack, use_container_width=True)

    st.markdown("---")

    st.subheader("📝 Análisis automático")
    st.write(f"""
    En la temporada **{season_selected}** se disputaron **{total_matches_s} partidos** con un total de **{total_goals_s} goles**,
    lo que supone una media de **{goals_per_match_s} goles por encuentro**.

    El equipo local ganó en **{pct_home_s}%** de los partidos, mientras que el visitante lo hizo en **{pct_away_s}%**.
    Los empates representaron un **{pct_draws_s}%** del total.

    Las diferencias entre ligas en cuanto a partidos disputados, goles totales y media de goles por partido
    permiten comparar estilos de juego y tendencias ofensivas entre países y temporadas.
    """)


# =====================================================
# 🔥 TAB 3 — GOALS BY MONTH (CORREGIDO)
# =====================================================

with tab3:
    st.header("🔥 Goles por mes y liga")

    st.markdown(
        "Media de **goles por partido** en cada mes de la temporada, "
        "para las ligas y temporadas seleccionadas en la barra lateral."
    )

    # Si por lo que sea no existe total_goals (seguridad extra)
    if "total_goals" not in filtered_df.columns:
        filtered_df["total_goals"] = (
            filtered_df["full_time_home"] + filtered_df["full_time_away"]
        )

    # Volvemos a definir el orden de meses por si acaso
    month_order = [
        "August", "September", "October", "November", "December",
        "January", "February", "March", "April", "May", "June"
    ]

    # Agrupar por mes y liga:
    #   - total_goals: suma de goles del mes
    #   - matches: nº de partidos del mes
    month_stats = (
        filtered_df
        .groupby(["league_name", "month_name"])
        .agg(
            total_goals=("total_goals", "sum"),
            matches=("match_id", "nunique")
        )
        .reset_index()
    )

    # Evitar divisiones por 0
    month_stats = month_stats[month_stats["matches"] > 0].copy()

    # Media de goles por partido
    month_stats["goals_per_match"] = (
        month_stats["total_goals"] / month_stats["matches"]
    )

    # Ordenar meses correctamente
    month_stats["month_name"] = pd.Categorical(
        month_stats["month_name"],
        categories=month_order,
        ordered=True
    )

    # Gráfico: media de goles por partido por mes y liga.
    chart_goals_month = (
        alt.Chart(month_stats)
        .mark_line(point=True)
        .encode(
            x=alt.X("month_name:N", title="Mes", sort=month_order),
            y=alt.Y("goals_per_match:Q", title="Goles por partido"),
            color=alt.Color("league_name:N", title="Liga"),
            tooltip=[
                "league_name",
                "month_name",
                alt.Tooltip("goals_per_match:Q", title="Goles/partido", format=",.2f"),
                "total_goals",
                "matches",
            ],
        )
    )

    st.altair_chart(chart_goals_month, use_container_width=True)

    st.markdown(
        """
        **Interpretación**  
        - Cada punto representa la **media de goles por partido** en ese mes para una liga.  
        - Si has seleccionado **varias temporadas en los filtros**, lo que ves es la media combinada
          de todas ellas (es decir, se tienen en cuenta todos los partidos de esas temporadas).
        """
    )



# =====================================================
# 🟦 TAB 4 — VENTAJA DE CASA (COMPLETO)
# =====================================================

with tab4:
    st.header("🟦 Ventaja de jugar en casa por mes")

    st.markdown(
        "Análisis de la **ventaja de jugar en casa** a lo largo del año. "
        "Se muestran los porcentajes de victorias locales, empates y victorias visitantes "
        "en función del mes, usando las **temporadas y ligas seleccionadas** en la barra lateral."
    )

    df_adv = filtered_df.copy()

    # Etiquetas legibles
    df_adv["resultado"] = df_adv["winner"].map(
        {
            "HOME_TEAM": "Victoria local",
            "AWAY_TEAM": "Victoria visitante",
            "DRAW": "Empate",
        }
    )

    # Orden de meses (temporada europea)
    month_order = [
        "August", "September", "October", "November", "December",
        "January", "February", "March", "April", "May", "June",
    ]
    df_adv["month_name"] = pd.Categorical(
        df_adv["month_name"], categories=month_order, ordered=True
    )

    # ============================
    # KPIs globales
    # ============================

    total_matches = len(df_adv)
    home_wins = (df_adv["winner"] == "HOME_TEAM").sum()
    away_wins = (df_adv["winner"] == "AWAY_TEAM").sum()
    draws = (df_adv["winner"] == "DRAW").sum()

    pct_home = round(home_wins / total_matches * 100, 1)
    pct_away = round(away_wins / total_matches * 100, 1)
    pct_draws = round(draws / total_matches * 100, 1)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Partidos analizados", total_matches)
    c2.metric("🏠 % Victorias local", f"{pct_home}%")
    c3.metric("🤝 % Empates", f"{pct_draws}%")
    c4.metric("🛫 % Victorias visitante", f"{pct_away}%")

    st.markdown("---")

    # ============================
    # 1️⃣ Perfil global por mes
    # ============================

    st.subheader("1️⃣ Perfil global de resultados por mes")

    global_month = (
        df_adv
        .groupby(["month_name", "resultado"])
        .size()
        .reset_index(name="count")
    )

    # Total de partidos por mes
    global_month["total_mes"] = global_month.groupby("month_name")["count"].transform("sum")
    global_month["pct"] = global_month["count"] / global_month["total_mes"] * 100

    chart_global = (
        alt.Chart(global_month)
        .mark_line(point=True)
        .encode(
            x=alt.X("month_name:N", title="Mes", sort=month_order),
            y=alt.Y("pct:Q", title="% de resultados"),
            color=alt.Color("resultado:N", title="Resultado"),
            tooltip=[
                "month_name",
                "resultado",
                alt.Tooltip("pct:Q", title="% resultados", format=",.1f"),
                "count",
                "total_mes",
            ],
        )
    )

    st.altair_chart(chart_global, use_container_width=True)

    st.markdown(
        """
        Cada línea muestra cómo evoluciona el porcentaje de resultados según el mes.
        Si seleccionas varias temporadas, se combinan todos los partidos de esas temporadas,
        de modo que el porcentaje es una **media real ponderada por número de partidos**.
        """
    )

    st.markdown("---")

        # ============================
    # 2️⃣ Ventaja de casa por mes y liga
    # ============================

    st.subheader("2️⃣ Ventaja de casa por mes y liga")

    league_month = (
        df_adv
        .groupby(["league_name", "month_name", "resultado"])
        .size()
        .reset_index(name="count")
    )

    # Total de partidos por mes y liga
    league_month["total_mes_liga"] = league_month.groupby(
        ["league_name", "month_name"]
    )["count"].transform("sum")

    # Eliminamos combinaciones sin partidos reales
    league_month = league_month[league_month["total_mes_liga"] > 0].copy()

    league_month["pct"] = league_month["count"] / league_month["total_mes_liga"] * 100

    # Aseguramos el orden de meses
    league_month["month_name"] = pd.Categorical(
        league_month["month_name"],
        categories=month_order,
        ordered=True
    )

    chart_league = (
        alt.Chart(league_month)
        .mark_line(point=True)
        .encode(
            x=alt.X("month_name:N", title="Mes", sort=month_order),
            y=alt.Y("pct:Q", title="% de resultados"),
            color=alt.Color("resultado:N", title="Resultado"),
            row=alt.Row("league_name:N", title="Liga"),   # 👈 AQUÍ el cambio importante
            tooltip=[
                "league_name",
                "month_name",
                "resultado",
                alt.Tooltip("pct:Q", title="% resultados", format=",.1f"),
                "count",
                "total_mes_liga",
            ],
        )
    )

    st.altair_chart(chart_league, use_container_width=True)

    # ============================
    # 3️⃣ Mapa de calor de victorias locales
    # ============================

    st.subheader("3️⃣ Mapa de calor: % de victorias locales por liga y mes")

    heat_home = (
        df_adv
        .assign(is_home_win=lambda d: (d["winner"] == "HOME_TEAM").astype(int))
        .groupby(["league_name", "month_name"])
        .agg(
            home_wins=("is_home_win", "sum"),
            matches=("match_id", "nunique"),
        )
        .reset_index()
    )

    heat_home = heat_home[heat_home["matches"] > 0].copy()
    heat_home["home_win_pct"] = heat_home["home_wins"] / heat_home["matches"] * 100
    heat_home["month_name"] = pd.Categorical(
        heat_home["month_name"], categories=month_order, ordered=True
    )

    heat_chart = (
        alt.Chart(heat_home)
        .mark_rect()
        .encode(
            x=alt.X("month_name:N", title="Mes", sort=month_order),
            y=alt.Y("league_name:N", title="Liga"),
            color=alt.Color(
                "home_win_pct:Q",
                title="% victorias local",
                scale=alt.Scale(scheme="blues"),
            ),
            tooltip=[
                "league_name",
                "month_name",
                alt.Tooltip("home_win_pct:Q", title="% victorias local", format=",.1f"),
                "home_wins",
                "matches",
            ],
        )
    )

    st.altair_chart(heat_chart, use_container_width=True)

    st.markdown(
        """
        Este mapa de calor resume de un vistazo qué ligas son más favorables al equipo local
        y en qué meses se nota más esa ventaja.
        """
    )



# =====================================================
# 💡 TAB 5 — INSIGHTS
# =====================================================

with tab5:
    st.header("💡 Insights extra sobre las ligas")

    # ---------- 5.1 Goles por partido según la estación del año ----------
    st.markdown("### 🌦️ Goles por partido según la estación del año")

    extra_df = filtered_df.copy()
    m = extra_df["date"].dt.month

    def month_to_season2(m_):
        if m_ in [12, 1, 2]:
            return "Invierno"
        elif m_ in [3, 4, 5]:
            return "Primavera"
        elif m_ in [6, 7, 8]:
            return "Verano"
        else:
            return "Otoño"

    extra_df["season_label"] = m.apply(month_to_season2)

    goals_by_season = (
        extra_df
        .groupby(["league_name", "season_label"], as_index=False)
        .agg(
            matches=("total_goals", "count"),
            avg_goals_per_match=("total_goals", "mean"),
        )
    )

    season_order = ["Invierno", "Primavera", "Verano", "Otoño"]

    # ---- Global por estación ----
    st.markdown("#### Comparación entre ligas por estación del año")

    bars_season_global = (
        alt.Chart(goals_by_season)
        .mark_bar()
        .encode(
            x=alt.X("season_label:N", title="Estación", sort=season_order),
            y=alt.Y("avg_goals_per_match:Q", title="Goles por partido", stack="zero"),
            color=alt.Color("league_name:N", title="Liga"),
            tooltip=[
                "league_name",
                "season_label",
                alt.Tooltip("matches:Q", title="Partidos"),
                alt.Tooltip(
                    "avg_goals_per_match:Q",
                    title="Goles/partido",
                    format=".2f",
                ),
            ],
        )
    )

    totals = (
        goals_by_season
        .groupby("season_label", as_index=False)
        .agg(total_gf=("avg_goals_per_match", "sum"))
    )

    text_totals = (
        alt.Chart(totals)
        .mark_text(dy=-10, fontSize=14, fontWeight="bold", color="white")
        .encode(
            x=alt.X("season_label:N", sort=season_order),
            y=alt.Y("total_gf:Q"),
            text=alt.Text("total_gf:Q", format=".2f"),
        )
    )

    chart_season_global_gf = (bars_season_global + text_totals).properties(
        width=900, height=300
    )

    st.altair_chart(chart_season_global_gf, use_container_width=True)

    # ---- Perfil estacional por liga ----
    st.markdown("#### Perfil estacional de goles por liga")

    liga_season_gf = st.selectbox(
        "Selecciona liga para ver su perfil estacional:",
        options=sorted(goals_by_season["league_name"].unique()),
        key="liga_season_gf",
    )

    gf_liga = goals_by_season[goals_by_season["league_name"] == liga_season_gf]

    base_season_liga = (
        alt.Chart(gf_liga)
        .encode(
            x=alt.X("season_label:N", title="Estación", sort=season_order),
            y=alt.Y("avg_goals_per_match:Q", title="Goles por partido"),
            color=alt.Color("season_label:N", title="Estación"),
            tooltip=[
                "league_name",
                "season_label",
                alt.Tooltip("matches:Q", title="Partidos"),
                alt.Tooltip(
                    "avg_goals_per_match:Q",
                    title="Goles/partido",
                    format=".2f",
                ),
            ],
        )
    )

    bars_season_liga = base_season_liga.mark_bar()
    text_season_liga = base_season_liga.mark_text(dy=-5).encode(
        text=alt.Text("avg_goals_per_match:Q", format=".2f")
    )

    chart_season_liga_gf = (bars_season_liga + text_season_liga).properties(
        width=900, height=300
    )

    st.altair_chart(chart_season_liga_gf, use_container_width=True)

    st.markdown(
        f"""
        En este gráfico puedes analizar si **{liga_season_gf}** es más goleadora en invierno, 
        si tiene picos en primavera, o si mantiene un comportamiento estable durante toda la temporada.
        """
    )

    st.markdown("---")

    # ------------------- 5.2 FORTALEZA CASA / FUERA -------------------
    st.markdown("### 🏠 vs 🚍 Fortaleza en casa y fuera")

    # Datos local
    home_rows = filtered_df[
        ["league_name", "home_team", "full_time_home", "full_time_away", "result"]
    ].copy()
    home_rows.rename(
        columns={
            "home_team": "team",
            "full_time_home": "goals_for",
            "full_time_away": "goals_against",
        },
        inplace=True,
    )
    home_rows["home_away"] = "Casa"
    home_rows["points"] = home_rows["result"].map({"H": 3, "D": 1, "A": 0})

    # Datos visitante
    away_rows = filtered_df[
        ["league_name", "away_team", "full_time_home", "full_time_away", "result"]
    ].copy()
    away_rows.rename(
        columns={
            "away_team": "team",
            "full_time_away": "goals_for",
            "full_time_home": "goals_against",
        },
        inplace=True,
    )
    away_rows["home_away"] = "Fuera"
    away_rows["points"] = away_rows["result"].map({"A": 3, "D": 1, "H": 0})

    teams_ha = pd.concat([home_rows, away_rows], ignore_index=True)

    view_mode = st.radio(
        "¿Qué quieres comparar?",
        ["Por equipo (dentro de una liga)", "Por liga (media de puntos)"],
        horizontal=True,
    )

    # -------- VISTA 1: POR EQUIPO --------
    if "equipo" in view_mode:

        team_strength = (
            teams_ha
            .groupby(["league_name", "team", "home_away"], as_index=False)
            .agg(
                matches=("points", "count"),
                points=("points", "sum"),
            )
        )
        team_strength["points_per_match"] = (
            team_strength["points"] / team_strength["matches"]
        )

        liga_sel_strength = st.selectbox(
            "Selecciona liga:",
            options=sorted(team_strength["league_name"].unique()),
            key="liga_sel_strength",
        )

        ts_liga = team_strength[team_strength["league_name"] == liga_sel_strength]

        ts_home = ts_liga[ts_liga["home_away"] == "Casa"].copy()
        ts_away = ts_liga[ts_liga["home_away"] == "Fuera"].copy()

        ts_home = ts_home.sort_values("points_per_match", ascending=False)
        ts_away = ts_away.sort_values("points_per_match", ascending=False)

        col_home, col_away = st.columns(2)

        with col_home:
            st.markdown("#### Puntos por partido en casa")

            base_home = (
                alt.Chart(ts_home)
                .encode(
                    x=alt.X(
                        "team:N",
                        title="Equipo",
                        sort=ts_home["team"].tolist(),
                    ),
                    y=alt.Y("points_per_match:Q", title="Pts/partido (casa)"),
                    tooltip=[
                        "team",
                        alt.Tooltip("matches:Q", title="Partidos"),
                        alt.Tooltip(
                            "points_per_match:Q",
                            title="Pts/partido",
                            format=".2f",
                        ),
                    ],
                )
            )

            bars_home = base_home.mark_bar()
            text_home = base_home.mark_text(dy=-5).encode(
                text=alt.Text("points_per_match:Q", format=".2f")
            )

            chart_home = (bars_home + text_home).properties(width=400, height=400)

            st.altair_chart(chart_home, use_container_width=True)

        with col_away:
            st.markdown("#### Puntos por partido fuera")

            base_away = (
                alt.Chart(ts_away)
                .encode(
                    x=alt.X(
                        "team:N",
                        title="Equipo",
                        sort=ts_away["team"].tolist(),
                    ),
                    y=alt.Y("points_per_match:Q", title="Pts/partido (fuera)"),
                    tooltip=[
                        "team",
                        alt.Tooltip("matches:Q", title="Partidos"),
                        alt.Tooltip(
                            "points_per_match:Q",
                            title="Pts/partido",
                            format=".2f",
                        ),
                    ],
                )
            )

            bars_away = base_away.mark_bar()
            text_away = base_away.mark_text(dy=-5).encode(
                text=alt.Text("points_per_match:Q", format=".2f")
            )

            chart_away = (bars_away + text_away).properties(width=400, height=400)

            st.altair_chart(chart_away, use_container_width=True)

        st.markdown(
            f"""
            • En el gráfico de la izquierda ves qué equipos de **{liga_sel_strength}** han sido 
            más fuertes en casa, ordenados de mayor a menor.  
            • En el de la derecha, lo mismo pero fuera de casa.  

            Esto te permite identificar:

            - Equipos muy dependientes del factor campo.  
            - Equipos que puntúan sorprendentemente bien fuera.  
            - Equipos débiles en ambos contextos.
            """
        )

    # -------- VISTA 2: POR LIGA --------
    else:

        league_strength = (
            teams_ha
            .groupby(["league_name", "home_away"], as_index=False)
            .agg(
                matches=("points", "count"),
                points=("points", "sum"),
            )
        )
        league_strength["points_per_match"] = (
            league_strength["points"] / league_strength["matches"]
        )

        base_league = (
            alt.Chart(league_strength)
            .encode(
                x=alt.X("league_name:N", title="Liga"),
                y=alt.Y("points_per_match:Q", title="Pts/partido"),
                color=alt.Color(
                    "home_away:N",
                    title="Condición",
                    scale=alt.Scale(domain=["Casa", "Fuera"], range=["#FFB347", "#4B9CD3"]),
                ),
                tooltip=[
                    "league_name",
                    "home_away",
                    alt.Tooltip("matches:Q", title="Partidos"),
                    alt.Tooltip(
                        "points_per_match:Q",
                        title="Pts/partido",
                        format=".2f",
                    ),
                ],
            )
        )

        bars_league = base_league.mark_bar()
        text_league = base_league.mark_text(dy=-5).encode(
            text=alt.Text("points_per_match:Q", format=".2f")
        )

        chart_league_strength = (bars_league + text_league).properties(
            width=900, height=350
        )

        st.altair_chart(chart_league_strength, use_container_width=True)

        st.markdown(
            """
            Aquí comparas en qué ligas el factor campo es más determinante 
            y en cuáles los equipos visitantes consiguen rascar más puntos.
            """
        )


# =====================================================
# 🏋️ TAB 6 — STRENGTH ANALYSIS (COMPLETO)
# =====================================================

with tab6:
    st.header("🏋️ Strength Analysis — Puntos y fortaleza de los equipos")

    st.markdown(
        """
        En esta pestaña analizamos la **fortaleza global de los equipos** por temporada, 
        a partir de los puntos conseguidos en casa y fuera.
        """
    )

    # Selector de temporada específica para el análisis de fuerza
    season_sel_strength = st.selectbox(
        "Selecciona temporada para analizar la fuerza de los equipos:",
        options=season_options,
        index=season_options.index(selected_seasons[0]) if selected_seasons else 0,
        key="season_strength",
    )

    df_season_pts = df[df["season_name"] == season_sel_strength].copy()

    # Selector de liga (opcional)
    liga_opts_strength = ["Todas las ligas"] + sorted(df_season_pts["league_name"].unique().tolist())
    liga_sel_strength_scope = st.selectbox(
        "Filtrar por liga (opcional):",
        options=liga_opts_strength,
        index=0,
        key="liga_scope_strength",
    )

    if liga_sel_strength_scope != "Todas las ligas":
        df_season_pts = df_season_pts[df_season_pts["league_name"] == liga_sel_strength_scope]

    if df_season_pts.empty:
        st.warning("No hay partidos para la combinación de temporada y liga seleccionadas.")
        st.stop()

    # =====================
    # Cálculo de puntos
    # =====================

    def points_from_row(row):
        if row["winner"] == "HOME_TEAM":
            return 3, 0
        elif row["winner"] == "AWAY_TEAM":
            return 0, 3
        else:
            return 1, 1

    df_season_pts[["home_points", "away_points"]] = df_season_pts.apply(
        lambda r: pd.Series(points_from_row(r)), axis=1
    )

    # Estadísticas por equipo en casa
    home_stats = (
        df_season_pts
        .groupby("home_team")
        .agg(
            home_matches=("match_id", "count"),
            home_points=("home_points", "sum"),
        )
        .reset_index()
        .rename(columns={"home_team": "team_name"})
    )

    # Estadísticas por equipo fuera
    away_stats = (
        df_season_pts
        .groupby("away_team")
        .agg(
            away_matches=("match_id", "count"),
            away_points=("away_points", "sum"),
        )
        .reset_index()
        .rename(columns={"away_team": "team_name"})
    )

    # Unir casa + fuera
    points_df = home_stats.merge(away_stats, on="team_name", how="outer").fillna(0.0)

    # Matches totales y puntos totales
    points_df["total_matches"] = points_df["home_matches"] + points_df["away_matches"]
    points_df["total_points"] = points_df["home_points"] + points_df["away_points"]

    # Puntos por partido
    points_df["home_ppm"] = points_df["home_points"] / points_df["home_matches"].replace(0, np.nan)
    points_df["away_ppm"] = points_df["away_points"] / points_df["away_matches"].replace(0, np.nan)
    points_df["ppm_total"] = points_df["total_points"] / points_df["total_matches"].replace(0, np.nan)

    # Añadimos la liga de cada equipo (a partir de los partidos)
    teams_league_home = (
        df_season_pts[["home_team", "league_name"]]
        .drop_duplicates()
        .rename(columns={"home_team": "team_name"})
    )
    teams_league_away = (
        df_season_pts[["away_team", "league_name"]]
        .drop_duplicates()
        .rename(columns={"away_team": "team_name"})
    )
    teams_league = pd.concat([teams_league_home, teams_league_away]).drop_duplicates()

    points_df = points_df.merge(teams_league, on="team_name", how="left")

    # ==========================
    # 1️⃣ Top 20 por puntos totales
    # ==========================

    st.subheader("1️⃣ Top 20 equipos por puntos totales")

    top_points = (
        points_df.sort_values("total_points", ascending=False)
        .head(20)
    )

    chart_points = (
        alt.Chart(top_points)
        .mark_bar()
        .encode(
            x=alt.X("total_points:Q", title="Puntos totales"),
            y=alt.Y("team_name:N", sort="-x", title="Equipo"),
            color=alt.Color("league_name:N", title="Liga"),
            tooltip=[
                "team_name",
                "league_name",
                "total_points",
                "total_matches",
                alt.Tooltip("ppm_total:Q", title="Pts/partido", format=".2f"),
            ],
        )
    )

    text_points = chart_points.mark_text(
        align="left",
        dx=3
    ).encode(
        text=alt.Text("total_points:Q", format=".0f")
    )

    st.altair_chart(chart_points + text_points, use_container_width=True)

    st.markdown(
        """
        Este ranking muestra los equipos más fuertes en la temporada seleccionada
        según los **puntos totales** conseguidos (casa + fuera).
        """
    )

    st.markdown("---")

    # ==========================
    # 2️⃣ Comparativa Casa vs Fuera (puntos/partido)
    # ==========================

    st.subheader("2️⃣ Comparativa de fortaleza en casa vs fuera")

    # Filtramos equipos con al menos algunos partidos
    scatter_df = points_df[
        (points_df["home_matches"] > 0) & (points_df["away_matches"] > 0)
    ].copy()

    scatter_df["diff_ppm"] = scatter_df["home_ppm"] - scatter_df["away_ppm"]

    chart_scatter = (
        alt.Chart(scatter_df)
        .mark_circle(size=80)
        .encode(
            x=alt.X("home_ppm:Q", title="Pts/partido en casa"),
            y=alt.Y("away_ppm:Q", title="Pts/partido fuera"),
            color=alt.Color("league_name:N", title="Liga"),
            tooltip=[
                "team_name",
                "league_name",
                alt.Tooltip("home_ppm:Q", title="PPM casa", format=".2f"),
                alt.Tooltip("away_ppm:Q", title="PPM fuera", format=".2f"),
                alt.Tooltip("diff_ppm:Q", title="Casa - Fuera", format=".2f"),
                "home_matches",
                "away_matches",
            ],
        )
    )

    diagonal = (
        alt.Chart(
            pd.DataFrame({"x": [0, 3], "y": [0, 3]})
        )
        .mark_line(strokeDash=[4, 4], color="gray")
        .encode(x="x:Q", y="y:Q")
    )

    st.altair_chart(diagonal + chart_scatter, use_container_width=True)

    st.markdown(
        """
        - Los puntos **por encima** de la diagonal representan equipos que son más fuertes en casa.  
        - Los puntos **por debajo** de la diagonal son equipos que rinden mejor fuera.  
        - Los que están cerca de la diagonal son equipos equilibrados.
        """
    )

    st.markdown("---")

    # ==========================
    # 3️⃣ Tabla resumen descargable
    # ==========================

    st.subheader("3️⃣ Tabla resumen de puntos por equipo")

    show_table = st.checkbox("Mostrar tabla completa de equipos", value=False)

    if show_table:
        # Ordenamos por puntos totales
        table_df = points_df.sort_values("total_points", ascending=False).copy()
        table_df_display = table_df[[
            "team_name",
            "league_name",
            "total_points",
            "total_matches",
            "home_points",
            "home_matches",
            "away_points",
            "away_matches",
            "ppm_total",
            "home_ppm",
            "away_ppm",
        ]]

        st.dataframe(table_df_display, use_container_width=True)

        csv_export = table_df_display.to_csv(index=False).encode("utf-8")
        st.download_button(
            "📥 Descargar tabla de puntos (CSV)",
            data=csv_export,
            file_name=f"strength_analysis_{season_sel_strength}.csv",
            mime="text/csv",
        )


# =====================================================
# 🏆 TAB 7 — CAMPEONES Y DESCENSOS (COMPARATIVO)
# =====================================================

with tab7:
    st.header("🏆 Campeones y Descensos — Comparativa entre ligas")

    st.markdown(
        """
        Este apartado compara el rendimiento de los **campeones** y los **equipos descendidos**
        entre las grandes ligas europeas para una misma temporada.

        Para poder comparar ligas con distinto número de partidos, además de los puntos totales
        se muestran métricas normalizadas:

        - **Puntos por partido (Pts/partido)**  
        - **Goles a favor por partido (GF/partido)**  
        - **Porcentaje de victorias (% victorias)**
        """
    )

    # Seleccionar temporada para la comparación
    season_sel_tab7 = st.selectbox(
        "Selecciona temporada:",
        options=season_options,
        index=season_options.index(selected_seasons[0]) if selected_seasons else 0,
        key="season_tab7",
    )

    df_season_comp = df[df["season_name"] == season_sel_tab7].copy()

    leagues_in_season = sorted(
        df_season_comp["league_name"].dropna().unique().tolist()
    )

    if not leagues_in_season:
        st.warning("No hay ligas con datos para esta temporada.")
        st.stop()

    # ==========================
    # Cálculo de tablas por liga
    # ==========================

    champions = []
    relegated = []

    for lg in leagues_in_season:
        df_league_season = df_season_comp[df_season_comp["league_name"] == lg].copy()
        if df_league_season.empty:
            continue

        table = compute_league_table(df_league_season)
        if table.empty:
            continue

        # Campeón (primera fila)
        champ = table.iloc[0]
        champions.append(
            {
                "league_name": lg,
                "team": champ["team"],
                "position": int(champ["position"]),
                "points": int(champ["points"]),
                "matches": int(champ["matches"]),
                "wins": int(champ["wins"]),
                "draws": int(champ["draws"]),
                "losses": int(champ["losses"]),
                "gf": int(champ["gf"]),
                "ga": int(champ["ga"]),
                "gd": int(champ["gd"]),
            }
        )

        # Descendidos: por defecto últimos 3 (o 2 si hay pocos equipos)
        n_teams = len(table)
        n_relegated = 3 if n_teams > 10 else 2
        releg_rows = table.tail(n_relegated)

        for _, row in releg_rows.iterrows():
            relegated.append(
                {
                    "league_name": lg,
                    "team": row["team"],
                    "position": int(row["position"]),
                    "points": int(row["points"]),
                    "matches": int(row["matches"]),
                    "wins": int(row["wins"]),
                    "draws": int(row["draws"]),
                    "losses": int(row["losses"]),
                    "gf": int(row["gf"]),
                    "ga": int(row["ga"]),
                    "gd": int(row["gd"]),
                }
            )

    if not champions:
        st.warning("No se ha podido construir clasificación para ninguna liga en esta temporada.")
        st.stop()

    champions_df = pd.DataFrame(champions)
    relegated_df = pd.DataFrame(relegated) if relegated else pd.DataFrame()

    # ====== Métricas normalizadas para campeones ======
    champions_df["points_per_match"] = champions_df["points"] / champions_df["matches"]
    champions_df["gf_per_match"] = champions_df["gf"] / champions_df["matches"]
    champions_df["win_rate"] = champions_df["wins"] / champions_df["matches"] * 100

    # ====== Métricas normalizadas para descendidos ======
    if not relegated_df.empty:
        relegated_df["points_per_match"] = relegated_df["points"] / relegated_df["matches"]
        relegated_df["gf_per_match"] = relegated_df["gf"] / relegated_df["matches"]
        relegated_df["win_rate"] = relegated_df["wins"] / relegated_df["matches"] * 100

    st.markdown(f"### 📅 Temporada seleccionada: **{season_sel_tab7}**")

    # ==========================
    # 1️⃣ Comparativa de campeones
    # ==========================

    st.subheader("1️⃣ Campeones por liga")

    col_info, col_chart = st.columns([2, 3])

    with col_info:
        st.markdown("#### Resumen de campeones (normalizado)")

        champs_display = champions_df.sort_values("points_per_match", ascending=False)[
            [
                "league_name",
                "team",
                "points",
                "matches",
                "points_per_match",
                "gf_per_match",
                "win_rate",
                "gf",
                "ga",
                "gd",
            ]
        ]

        st.dataframe(champs_display, use_container_width=True)

        st.caption(
            "Tabla ordenada por **Pts/partido** del campeón. "
            "Así puedes comparar mejor ligas con distinto número de jornadas."
        )

    with col_chart:
        st.markdown("#### Comparativa de campeones por métrica")

        metric_option = st.radio(
            "Métrica a comparar:",
            ["Puntos totales", "Pts/partido", "GF/partido", "% victorias"],
            horizontal=True,
            key="champ_metric",
        )

        if metric_option == "Puntos totales":
            y_field = "points"
            y_title = "Puntos del campeón"
        elif metric_option == "Pts/partido":
            y_field = "points_per_match"
            y_title = "Puntos por partido"
        elif metric_option == "GF/partido":
            y_field = "gf_per_match"
            y_title = "Goles a favor por partido"
        else:  # "% victorias"
            y_field = "win_rate"
            y_title = "% de victorias"

        chart_champs = (
            alt.Chart(champions_df)
            .mark_bar()
            .encode(
                x=alt.X("league_name:N", title="Liga"),
                y=alt.Y(f"{y_field}:Q", title=y_title),
                color=alt.Color("league_name:N", title="Liga"),
                tooltip=[
                    "league_name",
                    "team",
                    alt.Tooltip("points:Q", title="Puntos"),
                    alt.Tooltip("matches:Q", title="Partidos"),
                    alt.Tooltip("points_per_match:Q", title="Pts/partido", format=".2f"),
                    alt.Tooltip("gf_per_match:Q", title="GF/partido", format=".2f"),
                    alt.Tooltip("win_rate:Q", title="% victorias", format=".1f"),
                    alt.Tooltip("gf:Q", title="GF"),
                    alt.Tooltip("ga:Q", title="GC"),
                    alt.Tooltip("gd:Q", title="DG"),
                ],
            )
        )

        text_champs = chart_champs.mark_text(dy=-5).encode(
            text=alt.Text(f"{y_field}:Q", format=".2f" if y_field != "points" else ".0f")
        )

        st.altair_chart(chart_champs + text_champs, use_container_width=True)

        st.markdown(
            """
            Cambiando la métrica puedes comentar:
            - Si algún campeón destaca por **puntos totales** o por **Pts/partido**.  
            - Qué liga tiene al campeón más goleador (**GF/partido**).  
            - En qué liga el campeón ha tenido un **% de victorias** más alto.
            """
        )

    st.markdown("---")

    # ==========================
    # 2️⃣ Comparativa de descendidos
    # ==========================

    st.subheader("2️⃣ Equipos descendidos por liga")

    if relegated_df.empty:
        st.info("En esta temporada no se han detectado equipos descendidos (o la liga está incompleta en los datos).")
    else:
        # Ordenar por liga y posición
        relegated_df = relegated_df.sort_values(
            ["league_name", "position"], ascending=[True, True]
        )

        col_tab, col_chart = st.columns([2, 3])

        with col_tab:
            st.markdown("#### Tabla de descendidos (todas las ligas)")

            st.dataframe(
                relegated_df[
                    [
                        "league_name",
                        "position",
                        "team",
                        "points",
                        "matches",
                        "points_per_match",
                        "gf_per_match",
                        "win_rate",
                        "gf",
                        "ga",
                        "gd",
                    ]
                ],
                use_container_width=True,
            )

        with col_chart:
            st.markdown("#### Comparativa de descendidos por métrica")

            metric_releg = st.radio(
                "Métrica a comparar (descendidos):",
                ["Puntos totales", "Pts/partido", "GF/partido", "% victorias"],
                horizontal=True,
                key="releg_metric",
            )

            if metric_releg == "Puntos totales":
                y_field_r = "points"
                y_title_r = "Puntos"
            elif metric_releg == "Pts/partido":
                y_field_r = "points_per_match"
                y_title_r = "Puntos por partido"
            elif metric_releg == "GF/partido":
                y_field_r = "gf_per_match"
                y_title_r = "Goles a favor por partido"
            else:
                y_field_r = "win_rate"
                y_title_r = "% de victorias"

            chart_releg = (
                alt.Chart(relegated_df)
                .mark_bar()
                .encode(
                    x=alt.X("league_name:N", title="Liga"),
                    y=alt.Y(f"{y_field_r}:Q", title=y_title_r),
                    color=alt.Color("team:N", title="Equipo"),
                    tooltip=[
                        "league_name",
                        "team",
                        "position",
                        alt.Tooltip("points:Q", title="Puntos"),
                        alt.Tooltip("matches:Q", title="Partidos"),
                        alt.Tooltip("points_per_match:Q", title="Pts/partido", format=".2f"),
                        alt.Tooltip("gf_per_match:Q", title="GF/partido", format=".2f"),
                        alt.Tooltip("win_rate:Q", title="% victorias", format=".1f"),
                        alt.Tooltip("gf:Q", title="GF"),
                        alt.Tooltip("ga:Q", title="GC"),
                        alt.Tooltip("gd:Q", title="DG"),
                    ],
                )
            )

            text_releg = chart_releg.mark_text(dy=-5).encode(
                text=alt.Text(f"{y_field_r}:Q", format=".2f" if y_field_r != "points" else ".0f")
            )

            st.altair_chart(chart_releg + text_releg, use_container_width=True)

            st.markdown(
                """
                Aquí puedes ver en qué ligas los equipos descendidos:

                - Han sumado relativamente **pocos puntos** o han estado cerca de la salvación.  
                - Han tenido un **GF/partido** alto pero aun así han bajado.  
                - Han tenido un % de victorias muy bajo, típico de descensos muy claros.
                """
            )

    st.markdown("---")

    # ==========================
    # 3️⃣ Comentario guiado
    # ==========================

    st.subheader("3️⃣ Comentario para la presentación")

    st.markdown(
        """
        Con estas métricas normalizadas puedes cerrar el vídeo comparando:

        - Qué liga tiene al campeón más sólido en **Pts/partido** y **% de victorias**.  
        - En qué ligas los descendidos están relativamente cerca del resto (descenso competitivo)  
          y en cuáles están muy hundidos en puntos y victorias.  
        - Cómo cambia esta foto entre temporadas, si pruebas a cambiar el año en el selector de arriba.
        """
    )
