import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(page_title="AQI Analysis & Forecasting", layout="wide")

st.title("Air Quality Index (AQI) Analysis & Urban Pollution Trend Forecasting")
st.caption("CDA 403 Project | Luv Kumar | IIT Patna | Data Source: CPCB India (2015–2020)")

@st.cache_data
def load_data():
    df = pd.read_csv("cleaned_aqi.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    return df

@st.cache_data
def load_metrics():
    try:
        return pd.read_csv("model_evaluation_metrics.csv")
    except FileNotFoundError:
        return None

df = load_data()
metrics_df = load_metrics()

col_f1, col_f2 = st.columns(2)
with col_f1:
    city_list = ["All Cities"] + sorted(df["City"].dropna().unique().tolist())
    selected_city = st.selectbox("Select City", city_list)

with col_f2:
    selected_period = st.selectbox(
        "Select Time Period",
        ["Full Timeline (2015–2020)", "Pre-COVID (2015–2019)", "2020 Lockdown Impact"]
    )

filtered_df = df.copy()
if selected_city != "All Cities":
    filtered_df = filtered_df[filtered_df["City"] == selected_city]

if selected_period == "Pre-COVID (2015–2019)":
    filtered_df = filtered_df[filtered_df["Date"] < "2020-01-01"]
elif selected_period == "2020 Lockdown Impact":
    filtered_df = filtered_df[filtered_df["Date"] >= "2020-01-01"]

avg_aqi = filtered_df["AQI"].mean()

def get_aqi_status(val):
    if pd.isna(val): return "N/A"
    if val <= 100: return "Satisfactory (Green)"
    elif val <= 200: return "Moderate (Yellow)"
    elif val <= 300: return "Poor (Orange)"
    return "Very Poor (Red)"

city_mask = (df["City"] == selected_city) if selected_city != "All Cities" else True
pre_covid_avg = df[(df["Date"] < "2020-01-01") & city_mask]["AQI"].mean()
lockdown_avg = df[(df["Date"] >= "2020-03-25") & (df["Date"] <= "2020-05-31") & city_mask]["AQI"].mean()
drop_pct = ((lockdown_avg - pre_covid_avg) / pre_covid_avg) * 100 if pre_covid_avg and pre_covid_avg > 0 else 0

k1, k2, k3, k4 = st.columns(4)
k1.metric("Average AQI", f"{avg_aqi:.1f}" if pd.notna(avg_aqi) else "N/A")
k2.metric("2020 Lockdown Change", f"{drop_pct:.1f}%" if pd.notna(drop_pct) else "N/A")
k3.metric("Records Analyzed", f"{len(filtered_df):,}")
k4.metric("Air Quality Status", get_aqi_status(avg_aqi))

st.divider()

st.subheader("Daily AQI Trend")
daily_df = filtered_df.groupby("Date")["AQI"].mean().reset_index()

fig = go.Figure()
fig.add_trace(go.Scatter(
    x=daily_df["Date"], y=daily_df["AQI"],
    mode="lines", name="Actual AQI (Blue)", line=dict(color="#1f77b4", width=1.8)
))
fig.add_hline(y=100, line_dash="dot", line_color="green", annotation_text="100 - Satisfactory")
fig.add_hline(y=200, line_dash="dot", line_color="orange", annotation_text="200 - Moderate")
fig.add_hline(y=300, line_dash="dot", line_color="red", annotation_text="300 - Poor")
fig.update_layout(height=420, xaxis_title="Date", yaxis_title="AQI", hovermode="x unified", margin=dict(t=20, b=20))
st.plotly_chart(fig, use_container_width=True)
st.caption("Takeaway: Blue line shows actual daily AQI; winter peaks and the April 2020 lockdown drop are clearly visible against CPCB limits.")

st.divider()

c_left, c_right = st.columns(2)

with c_left:
    st.subheader("City-Wise Average AQI")
    city_avg = df.groupby("City")["AQI"].mean().sort_values(ascending=False).head(10).reset_index()
    fig_city = px.bar(city_avg, x="AQI", y="City", orientation="h", color="AQI", color_continuous_scale="OrRd")
    fig_city.update_layout(height=350, yaxis=dict(autorange="reversed"), margin=dict(t=20, b=20))
    st.plotly_chart(fig_city, use_container_width=True)
    st.caption("Takeaway: Top 10 cities by average AQI across the cleaned CPCB dataset.")

with c_right:
    st.subheader("Model Evaluation Metrics")
    if metrics_df is not None:
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)
        st.caption("Takeaway: Compare RMSE, MAE, and R² across models on the test period.")
    else:
        st.info("model_evaluation_metrics.csv not found in the current folder.")
    try:
        st.image("05_forecast_comparison.png", caption="Colab Forecast Comparison")
    except FileNotFoundError:
        pass
