import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import numpy as np
from pathlib import Path


st.set_page_config(page_title="Flight Delay Regression Dashboard", layout="wide")

st.title("Flight Delay Prediction Dashboard")
st.caption("Regression results for predicted arrrival delay in minutes")

pred_path = Path("data/predictions.csv")

if not pred_path.exists():
    st.error("data/predictions.csv not found. Run train_model.py first.")
    st.stop()

df = pd.read_csv(pred_path)

required_cols = {"actual_arrdelay", "predicted_arrdelay", "residual"}
if not required_cols.issubset(df.columns):
    st.error("predictions.csv is missing required columns.")
    st.stop()

#metrics

r2 = r2_score(df["actual_arrdelay"], df["predicted_arrdelay"])
rmse = np.sqrt(mean_squared_error(df["actual_arrdelay"], df["predicted_arrdelay"]))
mae = mean_absolute_error(df["actual_arrdelay"], df["predicted_arrdelay"])

c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows (test set)", f"{len(df):,}")
c2.metric("R2", f"{r2:.4f}")
c3.metric("RMSE (min)", f"{rmse:.2f}")
c4.metric("MAE (min)", f"{mae:.2f}")

st.divider()

#actual vs predicted
fig_scatter = px.scatter(
    df,
    x="actual_arrdelay",
    y="predicted_arrdelay",
    title="Actual vs Predicted Arrival Delay",
    opacity=0.5
)
fig_scatter.update_layout(xaxis_title="Actual Delay (min)", yaxis_title="Predicted Delay (min)")
st.plotly_chart(fig_scatter, use_container_width=True)

left, right = st.columns(2)

with left:
    fig_res = px.histogram(
        df,
        x="residual",
        nbins=60,
        title="Residual Distribution (Actual vs Predicted)"
    )
    fig_res.update_layout(xaxis_title="Residual (min)", yaxis_title="Count")
    st.plotly_chart(fig_res, use_container_width=True)

with right:
    fig_actual = px.histogram(
        df,
        x="actual_arrdelay",
        nbins=60,
        title="Actual Arrival Delay Distribution"
    )
    fig_actual.update_layout(xaxis_title="Actual Delay in minutes", yaxis_title="Count")
    st.plotly_chart(fig_actual, use_container_width=True)

st.divider()
st.subheader("Sample Predictions")
st.dataframe(df.head(20), use_container_width=True)