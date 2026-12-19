import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="Geomagnetic Intelligence",
    page_icon="🌍",
    layout="wide"
)

# ---------- Styling ----------
st.markdown("""
<style>
    .stApp { background: #08111f; color: #edf4ff; }
    [data-testid="stSidebar"] { background: #101d30; }
    div[data-testid="stMetric"] {
        background: #12233a; border: 1px solid #263e5c;
        padding: 16px; border-radius: 12px;
    }
    .hero {
        padding: 22px 24px; border-radius: 16px;
        background: linear-gradient(110deg, #122b4b, #182447);
        border: 1px solid #29496e; margin-bottom: 18px;
    }
    .muted { color: #a9bad0; }
    h1, h2, h3 { color: #f3f7ff; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>🌍 GEOMAGNETIC INTELLIGENCE</h1>
  <p class="muted">Solar-wind monitoring • Geomagnetic activity • Combined risk screening</p>
</div>
""", unsafe_allow_html=True)

st.warning(
    "The percentage shown here is an indicative screening score, NOT a calibrated "
    "probability of a geomagnetic storm or infrastructure failure. The starter "
    "dashboard uses transparent scaling of solar-wind speed, Kp and Dst. "
    "Replace this score with your validated Colab model probability when available."
)

# ---------- Data input ----------
with st.sidebar:
    st.header("Data")
    uploaded = st.file_uploader("Upload your cleaned CSV file", type=["csv"])
    st.caption("Expected measurements: timestamp/date, solar-wind speed, Kp and/or Dst.")
    st.divider()
    st.header("Risk score settings")
    st.caption("These are illustrative scaling ranges, not official storm thresholds.")
    speed_low = st.number_input("Solar-wind speed lower reference (km/s)", 100.0, 1000.0, 300.0, 25.0)
    speed_high = st.number_input("Solar-wind speed upper reference (km/s)", 200.0, 2000.0, 800.0, 25.0)
    kp_low = st.number_input("Kp lower reference", 0.0, 9.0, 0.0, 0.5)
    kp_high = st.number_input("Kp upper reference", 1.0, 9.0, 9.0, 0.5)
    dst_low = st.number_input("Dst quiet reference (nT)", -500.0, 0.0, 0.0, 10.0)
    dst_high = st.number_input("Dst disturbed reference (nT)", -800.0, -1.0, -200.0, 10.0)

def clamp01(x):
    return np.clip(x, 0, 1)

def compute_score(speed, kp, dst):
    components = []
    if pd.notna(speed):
        denom = max(speed_high - speed_low, 1)
        components.append(float(clamp01((speed - speed_low) / denom)))
    if pd.notna(kp):
        denom = max(kp_high - kp_low, 0.1)
        components.append(float(clamp01((kp - kp_low) / denom)))
    if pd.notna(dst):
        # More negative Dst maps to a higher disturbance component.
        denom = max(abs(dst_high - dst_low), 1)
        components.append(float(clamp01((dst_low - dst) / denom)))
    return (100 * float(np.mean(components))) if components else np.nan

def guess_column(columns, terms):
    for c in columns:
        low = str(c).lower().replace("_", " ").replace("-", " ")
        if any(t in low for t in terms):
            return c
    return None

if uploaded is None:
    st.info("Upload your cleaned OMNI/geomagnetic CSV to populate the dashboard. You can still explore the layout using the manual-reading panel below.")
    data = None
else:
    try:
        data = pd.read_csv(uploaded)
        if data.empty:
            st.error("The uploaded CSV has no rows.")
            data = None
    except Exception as e:
        st.error(f"Could not read this CSV: {e}")
        data = None

if data is not None:
    st.subheader("Map your dataset columns")
    cols = list(data.columns)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        date_guess = guess_column(cols, ["datetime", "timestamp", "date", "time"])
        date_col = st.selectbox("Date/time column (optional)", ["None"] + cols,
                                index=(cols.index(date_guess) + 1) if date_guess in cols else 0)
    with c2:
        speed_guess = guess_column(cols, ["speed", "sw plasma speed", "solar wind"])
        speed_col = st.selectbox("Solar-wind speed", ["None"] + cols,
                                 index=(cols.index(speed_guess) + 1) if speed_guess in cols else 0)
    with c3:
        kp_guess = guess_column(cols, ["kp"])
        kp_col = st.selectbox("Kp index", ["None"] + cols,
                              index=(cols.index(kp_guess) + 1) if kp_guess in cols else 0)
    with c4:
        dst_guess = guess_column(cols, ["dst"])
        dst_col = st.selectbox("Dst index", ["None"] + cols,
                               index=(cols.index(dst_guess) + 1) if dst_guess in cols else 0)

    work = data.copy()
    for col in [speed_col, kp_col, dst_col]:
        if col != "None":
            work[col] = pd.to_numeric(work[col], errors="coerce")

    if date_col != "None":
        work["_dashboard_time"] = pd.to_datetime(work[date_col], errors="coerce")
        work = work.sort_values("_dashboard_time")

    speed_series = work[speed_col] if speed_col != "None" else pd.Series(np.nan, index=work.index)
    kp_series = work[kp_col] if kp_col != "None" else pd.Series(np.nan, index=work.index)
    dst_series = work[dst_col] if dst_col != "None" else pd.Series(np.nan, index=work.index)

    work["Indicative risk score (%)"] = [
        compute_score(s, k, d) for s, k, d in zip(speed_series, kp_series, dst_series)
    ]

    latest = work.dropna(subset=["Indicative risk score (%)"]).tail(1)
    if latest.empty:
        st.error("Select at least one valid numeric measurement column (solar-wind speed, Kp or Dst).")
    else:
        row = latest.iloc[0]
        score = float(row["Indicative risk score (%)"])
        a, b, c, d = st.columns(4)
        a.metric("Solar-wind speed", f"{row[speed_col]:.1f} km/s" if speed_col != "None" and pd.notna(row[speed_col]) else "N/A")
        b.metric("Geomagnetic Kp", f"{row[kp_col]:.1f}" if kp_col != "None" and pd.notna(row[kp_col]) else "N/A")
        c.metric("Geomagnetic Dst", f"{row[dst_col]:.1f} nT" if dst_col != "None" and pd.notna(row[dst_col]) else "N/A")
        d.metric("Indicative risk score", f"{score:.1f}%")

        st.subheader("Combined activity screening")
        gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": "%"},
            title={"text": "Indicative combined score"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#42a5f5"},
                "steps": [
                    {"range": [0, 25], "color": "#173e36"},
                    {"range": [25, 50], "color": "#665b24"},
                    {"range": [50, 75], "color": "#74451f"},
                    {"range": [75, 100], "color": "#6b2934"},
                ],
            }
        ))
        gauge.update_layout(height=280, paper_bgcolor="rgba(0,0,0,0)", font_color="#edf4ff", margin=dict(l=20,r=20,t=55,b=10))
        st.plotly_chart(gauge, use_container_width=True)

        st.caption(
            "Score calculation: average of available normalized components. "
            "Solar-wind speed is scaled between the configured reference values; "
            "Kp is scaled across its configured range; Dst is scaled so increasingly "
            "negative values raise the disturbance component. This is a transparent "
            "screening index, not a scientific probability."
        )

        st.subheader("Measurements over time")
        x = "_dashboard_time" if date_col != "None" else work.index
        if speed_col != "None":
            fig = px.line(work, x=x, y=speed_col, title="Solar-wind speed (km/s)")
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)
        if kp_col != "None":
            fig = px.line(work, x=x, y=kp_col, title="Geomagnetic Kp index")
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)
        if dst_col != "None":
            fig = px.line(work, x=x, y=dst_col, title="Geomagnetic Dst index (nT)")
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Solar wind vs geomagnetic response")
        if speed_col != "None" and (kp_col != "None" or dst_col != "None"):
            ycol = kp_col if kp_col != "None" else dst_col
            scatter = px.scatter(
                work, x=speed_col, y=ycol,
                color="Indicative risk score (%)",
                hover_data=[c for c in [kp_col, dst_col] if c != "None"],
                title=f"Solar-wind speed compared with {ycol}"
            )
            scatter.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(scatter, use_container_width=True)
        else:
            st.info("Select solar-wind speed and at least one geomagnetic index (Kp or Dst) to see the comparison scatter plot.")

        st.subheader("Recent records")
        st.dataframe(work.tail(20), use_container_width=True)

        csv = work.to_csv(index=False).encode("utf-8")
        st.download_button("Download dashboard data with indicative score", csv, "geomagnetic_dashboard_output.csv", "text/csv")

# Manual readings make the interface testable before a dataset is uploaded.
with st.expander("Try individual readings (optional)"):
    st.write("Enter a single set of measurements to see the indicative screening score.")
    m1, m2, m3 = st.columns(3)
    with m1:
        manual_speed = st.number_input("Solar-wind speed (km/s)", min_value=0.0, max_value=3000.0, value=400.0)
    with m2:
        manual_kp = st.number_input("Kp index", min_value=0.0, max_value=9.0, value=2.0, step=0.5)
    with m3:
        manual_dst = st.number_input("Dst (nT)", min_value=-800.0, max_value=200.0, value=-20.0)
    manual_score = compute_score(manual_speed, manual_kp, manual_dst)
    st.metric("Indicative combined risk score", f"{manual_score:.1f}%")
    st.caption("This manual score uses the same illustrative scaling as the CSV view; it is not a validated storm probability.")

st.divider()
st.markdown(
    "<p class='muted'>PS06 • Geomagnetic Storm Intelligence | "
    "Historical-data dashboard starter. Not an operational space-weather warning system.</p>",
    unsafe_allow_html=True
)
