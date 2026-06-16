import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
import streamlit as st

st.set_page_config(
    page_title="TARDIS - SNCF Delay Dashboard",
    page_icon="🚆",
    layout="wide",
)

st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }

        .stApp {
            background-color: #080c14;
        }

        [data-testid="stSidebar"] {
            background-color: #0d1117;
            border-right: 1px solid #1c2333;
        }

        [data-testid="stSidebar"] h1 {
            color: #e6edf3;
            font-size: 16px;
            font-weight: 600;
            letter-spacing: 2px;
            text-transform: uppercase;
        }

        [data-testid="stMetric"] {
            background: linear-gradient(135deg, #0d1117 0%, #161b22 100%);
            border: 1px solid #1c2333;
            border-top: 2px solid #4a9eff;
            border-radius: 12px;
            padding: 24px;
            transition: transform 0.2s;
        }

        [data-testid="stMetric"]:hover {
            transform: translateY(-2px);
        }

        [data-testid="stMetricValue"] {
            color: #ffffff;
            font-size: 34px;
            font-weight: 700;
            letter-spacing: -1px;
        }

        [data-testid="stMetricLabel"] {
            color: #4a9eff;
            font-size: 11px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 2px;
        }

        h1 {
            color: #ffffff;
            font-size: 28px;
            font-weight: 700;
            letter-spacing: -0.5px;
        }

        h2, h3 {
            color: #e6edf3;
            font-weight: 600;
            font-size: 15px;
            text-transform: uppercase;
            letter-spacing: 1.5px;
            border-bottom: 1px solid #1c2333;
            padding-bottom: 10px;
            margin-bottom: 16px;
        }

        .stButton > button {
            background: linear-gradient(135deg, #4a9eff 0%, #2a7fdf 100%);
            color: white;
            border: none;
            border-radius: 8px;
            padding: 12px 30px;
            font-weight: 600;
            font-size: 14px;
            letter-spacing: 0.5px;
            width: 100%;
            transition: all 0.2s;
        }

        .stButton > button:hover {
            background: linear-gradient(135deg, #5aacff 0%, #3a8fef 100%);
            transform: translateY(-1px);
            box-shadow: 0 4px 15px rgba(74, 158, 255, 0.3);
        }

        hr {
            border-color: #1c2333;
            margin: 24px 0;
        }

        p, label, .stMarkdown {
            color: #8b949e;
        }

        [data-testid="stSelectbox"] > div,
        [data-testid="stMultiSelect"] > div {
            background-color: #161b22;
            border: 1px solid #1c2333;
            border-radius: 8px;
        }

        .stAlert {
            border-radius: 8px;
        }

        .stCaption {
            color: #484f58;
            font-size: 12px;
        }
    </style>
""", unsafe_allow_html=True)


def style_ax(ax, fig):
    bg = "#0d1117"
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)
    ax.tick_params(colors="#8b949e", labelsize=9)
    ax.xaxis.label.set_color("#8b949e")
    ax.yaxis.label.set_color("#8b949e")
    ax.title.set_color("#e6edf3")
    for spine in ax.spines.values():
        spine.set_edgecolor("#1c2333")
    ax.grid(color="#1c2333", linewidth=0.5, linestyle="--", alpha=0.7)


@st.cache_data
def load_data():
    df = pd.read_csv("cleaned_dataset.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    return df


@st.cache_resource
def load_model():
    model = joblib.load("model.joblib")
    encoders = joblib.load("encoders.joblib")
    features = joblib.load("features.joblib")
    return model, encoders, features


df = load_data()
model, encoders, features = load_model()
TARGET = "Average delay of all trains at arrival"

# sidebar
st.sidebar.title("Filters")
all_stations = sorted(df["Departure station"].unique())
selected_stations = st.sidebar.multiselect(
    "Departure station",
    all_stations,
    default=all_stations[:5],
)
year_min, year_max = int(df["year"].min()), int(df["year"].max())
year_range = st.sidebar.slider("Year range", year_min, year_max, (year_min, year_max))
seasons = st.sidebar.multiselect(
    "Season",
    ["Winter", "Spring", "Summer", "Autumn"],
    default=["Winter", "Spring", "Summer", "Autumn"],
)

mask = (
    df["Departure station"].isin(selected_stations)
    & df["year"].between(*year_range)
    & df["season"].isin(seasons)
)
filtered = df[mask]

# header
st.title("TARDIS")
st.markdown("Train Arrival Delay Interactive System &nbsp;·&nbsp; SNCF")
st.markdown("---")

# KPIs
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total route-months", f"{len(filtered):,}")
c2.metric("Avg arrival delay", f"{filtered[TARGET].mean():.1f} min")
c3.metric("Punctuality rate", f"{filtered['punctuality_rate'].mean():.1f} %")
c4.metric("Cancellation rate", f"{filtered['cancellation_rate'].mean():.2f} %")

st.markdown("---")

# row 1
col1, col2 = st.columns(2)

with col1:
    st.subheader("Delay distribution")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    style_ax(ax, fig)
    n, bins, patches = ax.hist(
        filtered[TARGET].dropna(), bins=40,
        color="#4a9eff", edgecolor="#080c14", linewidth=0.4, alpha=0.9
    )
    mean_val = filtered[TARGET].mean()
    ax.axvline(mean_val, color="#ff6b6b", linestyle="--", linewidth=1.5,
               label=f"Mean = {mean_val:.1f} min")
    ax.set_xlabel("Avg arrival delay (min)")
    ax.set_ylabel("Frequency")
    ax.legend(facecolor="#0d1117", edgecolor="#1c2333",
              labelcolor="#e6edf3", fontsize=9)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

with col2:
    st.subheader("Delay over time")
    monthly = filtered.groupby("Date")[TARGET].mean().reset_index()
    fig, ax = plt.subplots(figsize=(6, 3.5))
    style_ax(ax, fig)
    ax.plot(monthly["Date"], monthly[TARGET],
            color="#4a9eff", linewidth=2, zorder=3)
    ax.fill_between(monthly["Date"], monthly[TARGET],
                    alpha=0.1, color="#4a9eff")
    ax.set_xlabel("Date")
    ax.set_ylabel("Avg delay (min)")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# row 2
col3, col4 = st.columns(2)

with col3:
    st.subheader("Delay by departure station")
    station_avg = (
        filtered.groupby("Departure station")[TARGET]
        .mean()
        .sort_values(ascending=True)
        .tail(12)
    )
    fig, ax = plt.subplots(figsize=(6, 4))
    style_ax(ax, fig)
    colors = ["#4a9eff" if v < station_avg.max() else "#ff6b6b"
              for v in station_avg.values]
    ax.barh(station_avg.index, station_avg.values,
            color=colors, edgecolor="#080c14", linewidth=0.4)
    ax.set_xlabel("Avg arrival delay (min)")
    ax.tick_params(axis="y", labelsize=8)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

with col4:
    st.subheader("Delay by season")
    season_order = ["Winter", "Spring", "Summer", "Autumn"]
    season_data = df.groupby("season")[TARGET].mean()
    season_vals = [season_data.get(s, 0) for s in season_order]
    season_colors = ["#4a9eff", "#4a9eff", "#ff6b6b", "#4a9eff"]

    fig, ax = plt.subplots(figsize=(6, 4))
    style_ax(ax, fig)
    bars = ax.bar(season_order, season_vals,
                  color=season_colors, edgecolor="#080c14",
                  linewidth=0.4, width=0.5)
    for bar, val in zip(bars, season_vals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.1,
                f"{val:.1f}", ha="center", va="bottom",
                color="#e6edf3", fontsize=10, fontweight="600")
    ax.set_ylabel("Avg delay (min)")
    ax.set_ylim(0, max(season_vals) * 1.2)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# heatmap
st.markdown("---")
st.subheader("Correlation heatmap")

corr_cols = [
    TARGET,
    "Number of cancelled trains",
    "Average journey time",
    "Pct delay due to external causes",
    "Pct delay due to infrastructure",
    "Pct delay due to traffic management",
    "punctuality_rate",
    "cancellation_rate",
]
short_names = [
    "Arrival delay",
    "Cancelled trains",
    "Journey time",
    "External causes",
    "Infrastructure",
    "Traffic mgmt",
    "Punctuality rate",
    "Cancellation rate",
]
corr = filtered[corr_cols].corr()
corr.columns = short_names
corr.index = short_names

fig, ax = plt.subplots(figsize=(10, 6))
style_ax(ax, fig)
mask_tri = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(
    corr,
    mask=mask_tri,
    annot=True,
    fmt=".2f",
    cmap=sns.diverging_palette(220, 10, as_cmap=True),
    linewidths=0.5,
    linecolor="#080c14",
    vmin=-1,
    vmax=1,
    ax=ax,
    annot_kws={"color": "#e6edf3", "fontsize": 9},
)
ax.tick_params(axis="x", rotation=30, labelsize=9)
ax.tick_params(axis="y", rotation=0, labelsize=9)
plt.tight_layout()
st.pyplot(fig)
plt.close()

# prediction
st.markdown("---")
st.subheader("Predict delay")
st.markdown("Enter journey parameters to get an estimated average arrival delay.")

p1, p2, p3 = st.columns(3)

with p1:
    dep_station = st.selectbox("Departure station", sorted(df["Departure station"].unique()))
    arr_station = st.selectbox("Arrival station", sorted(df["Arrival station"].unique()))
    service = st.selectbox("Service type", sorted(df["Service"].dropna().unique()))

with p2:
    journey_time = st.slider("Journey time (min)", 30, 400, 120)
    month = st.slider("Month", 1, 12, 6)
    year = st.slider("Year", year_min, 2030, 2025)
    is_summer = 1 if month in [7, 8] else 0

with p3:
    pct_external  = st.slider("% External causes", 0.0, 100.0, float(round(df["Pct delay due to external causes"].mean(), 1)))
    pct_infra     = st.slider("% Infrastructure", 0.0, 100.0, float(round(df["Pct delay due to infrastructure"].mean(), 1)))
    pct_traffic   = st.slider("% Traffic mgmt", 0.0, 100.0, float(round(df["Pct delay due to traffic management"].mean(), 1)))
    pct_rolling   = st.slider("% Rolling stock", 0.0, 100.0, float(round(df["Pct delay due to rolling stock"].mean(), 1)))
    pct_station   = st.slider("% Station mgmt", 0.0, 100.0, float(round(df["Pct delay due to station management and equipment reuse"].mean(), 1)))
    pct_passenger = st.slider("% Passenger handling", 0.0, 100.0, float(round(df["Pct delay due to passenger handling (crowding, disabled persons, connections)"].mean(), 1)))
    n_scheduled   = st.number_input("Scheduled trains", 100, 2000, 500)


def safe_encode(enc, val):
    if val in enc.classes_:
        return enc.transform([val])[0]
    return 0


if st.button("Predict delay", type="primary"):
    if dep_station == arr_station:
        st.error("Departure station and arrival station cannot be the same.")
    else:
        row = {
            "Departure station": safe_encode(encoders["Departure station"], dep_station),
            "Arrival station":   safe_encode(encoders["Arrival station"], arr_station),
            "Service":           safe_encode(encoders["Service"], service),
            "Average journey time":        journey_time,
            "month":                       month,
            "year":                        year,
            "is_summer":                   is_summer,
            "Number of scheduled trains":  n_scheduled,
            "Pct delay due to external causes":        pct_external,
            "Pct delay due to infrastructure":         pct_infra,
            "Pct delay due to traffic management":     pct_traffic,
            "Pct delay due to rolling stock":          pct_rolling,
            "Pct delay due to station management and equipment reuse": pct_station,
            "Pct delay due to passenger handling (crowding, disabled persons, connections)": pct_passenger,
        }

        X_pred = pd.DataFrame([row])[features]
        prediction = max(0, model.predict(X_pred)[0])

        if prediction < 5:
            level, color = "Low", "#2ea043"
        elif prediction < 15:
            level, color = "Moderate", "#d29922"
        elif prediction < 30:
            level, color = "High", "#f0883e"
        else:
            level, color = "Severe", "#f85149"

        st.markdown(f"""
            <div style="
                background: linear-gradient(135deg, #0d1117, #161b22);
                border: 1px solid #1c2333;
                border-left: 4px solid {color};
                border-radius: 8px;
                padding: 20px 24px;
                margin: 16px 0;
            ">
                <p style="color: #8b949e; font-size: 12px; font-weight: 600;
                          text-transform: uppercase; letter-spacing: 2px; margin: 0 0 8px 0;">
                    Predicted average arrival delay
                </p>
                <p style="color: #ffffff; font-size: 36px; font-weight: 700;
                          letter-spacing: -1px; margin: 0 0 4px 0;">
                    {prediction:.1f} <span style="font-size: 18px; color: #8b949e;">minutes</span>
                </p>
                <span style="
                    background-color: {color}22;
                    color: {color};
                    border: 1px solid {color}44;
                    border-radius: 20px;
                    padding: 4px 12px;
                    font-size: 12px;
                    font-weight: 600;
                ">{level}</span>
            </div>
        """, unsafe_allow_html=True)

        importances = pd.Series(
            model.feature_importances_, index=features
        ).sort_values(ascending=True)

        short_feature_names = {
            "Departure station": "Departure station",
            "Arrival station": "Arrival station",
            "Service": "Service",
            "Average journey time": "Journey time",
            "month": "Month",
            "year": "Year",
            "is_summer": "Is summer",
            "Number of scheduled trains": "Scheduled trains",
            "Pct delay due to external causes": "External causes",
            "Pct delay due to infrastructure": "Infrastructure",
            "Pct delay due to traffic management": "Traffic mgmt",
            "Pct delay due to rolling stock": "Rolling stock",
            "Pct delay due to station management and equipment reuse": "Station mgmt",
            "Pct delay due to passenger handling (crowding, disabled persons, connections)": "Passenger handling",
        }
        importances.index = [short_feature_names.get(i, i) for i in importances.index]

        fig, ax = plt.subplots(figsize=(8, 5))
        style_ax(ax, fig)
        bars = ax.barh(importances.index, importances.values,
                       color="#4a9eff", edgecolor="#080c14", linewidth=0.4)
        bars[-1].set_color("#ff6b6b")
        ax.set_xlabel("Importance")
        ax.set_title("Feature importance", pad=12)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

st.markdown("---")
st.caption("TARDIS — Epitech Data Analysis Project")