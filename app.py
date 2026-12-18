
import streamlit as st
import pandas as pd
import joblib
import calendar

# Load model and city names
model = joblib.load("weather_model.pkl")
cities = joblib.load("weather_cities.pkl")

# Page configuration
st.set_page_config(
    page_title="Weather Prediction System",
    page_icon="🌤️",
    layout="centered"
)

st.title("🌤️ Weather Prediction System")

st.write(
    "Predict the expected monthly average temperature "
    "using historical weather data."
)

st.divider()

st.subheader("Select Weather Details")

city = st.selectbox("Select City", cities)

month = st.selectbox(
    "Select Month",
    range(1, 13),
    format_func=lambda x: calendar.month_name[x]
)

year = st.number_input(
    "Select Year",
    min_value=2027,
    max_value=2050,
    value=2027
)

if st.button("Predict Temperature"):

    input_data = pd.DataFrame({
        "city": [city],
        "month": [month]
    })

    prediction = model.predict(input_data)[0]

    st.success("Prediction Completed!")

    st.metric(
        "Expected Monthly Average Temperature",
        f"{prediction:.2f} °C"
    )

    st.write("**City:**", city)
    st.write("**Month:**", calendar.month_name[month])
    st.write("**Selected Year:**", year)

    st.info(
        "This is a historical seasonal-average estimate. "
        "The selected year does not change the prediction "
        "because the current model does not use year as an input."
    )

st.divider()

st.caption("Weather Prediction System | Random Forest Regression")
