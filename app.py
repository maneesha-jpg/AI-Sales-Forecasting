import streamlit as st
import pandas as pd
import plotly.express as px
from prophet import Prophet
from sklearn.metrics import mean_absolute_error

# ----------------------
# PAGE CONFIG
# ----------------------
st.set_page_config(page_title="AI Sales Dashboard", layout="wide")
st.title("📱 AI Sales Analysis & Forecasting Dashboard")

# ----------------------
# LOAD DATA
# ----------------------
data = pd.read_csv("data/sales.csv")
data["Date"] = pd.to_datetime(data["Date"])

# ----------------------
# SIDEBAR FILTERS
# ----------------------
st.sidebar.header("🔍 Filters")

country = st.sidebar.selectbox("Select Country", sorted(data["Country"].unique()))
brand = st.sidebar.selectbox("Select Brand", data["Brand"].unique())

filtered = data[(data["Country"] == country) & (data["Brand"] == brand)]

# ----------------------
# KPI METRICS
# ----------------------
st.subheader("📊 Key Performance Indicators")

col1, col2, col3, col4 = st.columns(4)

col1.metric("💰 Sales", int(filtered["Sales"].sum()))
col2.metric("📈 Profit", int(filtered["Profit"].sum()))
col3.metric("🛒 Orders", int(filtered["Orders"].sum()))
col4.metric("🏷 Avg Discount", round(filtered["Discount"].mean(), 2))

# ----------------------
# TOP 10 COUNTRIES
# ----------------------
st.subheader("🌍 Top 10 Countries by Sales")

top_countries = data.groupby("Country")["Sales"].sum().nlargest(10).reset_index()
fig_top = px.bar(top_countries, x="Country", y="Sales", color="Country")
st.plotly_chart(fig_top, use_container_width=True)

# ----------------------
# BRAND COMPARISON
# ----------------------
st.subheader("📱 iPhone vs Android Comparison")

brand_data = data.groupby("Brand")["Sales"].sum().reset_index()
fig_brand = px.bar(brand_data, x="Brand", y="Sales", color="Brand")
st.plotly_chart(fig_brand, use_container_width=True)

# ----------------------
# COUNTRY-WISE SALES
# ----------------------
st.subheader("🌍 Country-wise Sales Distribution")

country_data = data.groupby("Country")["Sales"].sum().reset_index()
fig_country = px.pie(country_data, names="Country", values="Sales")
st.plotly_chart(fig_country, use_container_width=True)

# ----------------------
# MONTHLY TREND
# ----------------------
st.subheader("📈 Monthly Sales Trend")

data["Month"] = data["Date"].dt.to_period("M").astype(str)
monthly_sales = data.groupby("Month")["Sales"].sum().reset_index()

fig_month = px.line(monthly_sales, x="Month", y="Sales")
st.plotly_chart(fig_month, use_container_width=True)

# ----------------------
# FILTERED SALES TREND
# ----------------------
st.subheader("📊 Selected Sales Trend")

fig_filtered = px.line(filtered, x="Date", y="Sales")
st.plotly_chart(fig_filtered, use_container_width=True)

# ----------------------
# PROPHET FORECASTING
# ----------------------
st.subheader("🔮 Sales Forecasting (Prophet Model)")

df = data[["Date", "Sales"]]
df.columns = ["ds", "y"]

model = Prophet()
model.fit(df)

future = model.make_future_dataframe(periods=30)
forecast = model.predict(future)

fig_forecast = px.line(forecast, x="ds", y="yhat", title="Future Sales Prediction")
st.plotly_chart(fig_forecast, use_container_width=True)

# ----------------------
# MODEL ACCURACY (FIXED)
# ----------------------
st.subheader("📊 Model Accuracy (MAE)")

# Only compare historical data (FIXED ERROR)
forecast_filtered = forecast[forecast["ds"].isin(df["ds"])]

actual = df["y"]
predicted = forecast_filtered["yhat"]

mae = mean_absolute_error(actual, predicted)

st.info(f"Mean Absolute Error (Prophet): {round(mae,2)}")

# ----------------------
# DISCOUNT VS SALES
# ----------------------
st.subheader("💸 Discount vs Sales Analysis")

fig_discount = px.scatter(data, x="Discount", y="Sales", color="Brand")
st.plotly_chart(fig_discount, use_container_width=True)

# ----------------------
# DOWNLOAD DATA
# ----------------------
st.subheader("📥 Download Filtered Data")

csv = filtered.to_csv(index=False).encode('utf-8')

st.download_button(
    label="Download CSV",
    data=csv,
    file_name="filtered_sales.csv",
    mime="text/csv"
)

# ----------------------
# BUSINESS INSIGHTS
# ----------------------
st.subheader("💡 Business Insights")

if filtered["Sales"].sum() > 20000:
    st.success("High Sales Region! Increase stock and marketing.")
else:
    st.warning("Sales are moderate. Improve promotions.")

best_brand = data.groupby("Brand")["Sales"].sum().idxmax()
st.info(f"Top Performing Brand Overall: {best_brand}")

# ----------------------
# FOOTER
# ----------------------
st.markdown("---")
st.caption("Final Year Project | AI Sales Forecasting Dashboard")