
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Weather Prediction System",
    page_icon="🌦️",
    layout="centered"
)

# Load model
@st.cache_resource
def load_model():
    model = joblib.load("weather_model.pkl")
    cities = joblib.load("weather_cities.pkl")
    return model, cities

model, cities = load_model()

# Heading
st.title("🌦️ Weather Prediction System")
st.subheader("🌍 Smart Weather Prediction Using Machine Learning")

st.info(
    "Enter weather conditions below to predict the estimated temperature."
)

st.divider()

# City and Month
st.header("📍 Location Details")

city = st.selectbox("🏙️ Select City", cities)

month_names = [
    "January", "February", "March", "April",
    "May", "June", "July", "August",
    "September", "October", "November", "December"
]

month_name = st.selectbox("📅 Select Month", month_names)
month = month_names.index(month_name) + 1

st.divider()

# Weather Inputs
st.header("🌤️ Weather Conditions")
st.caption("Enter the following weather measurements.")

cloud_cover = st.number_input(
    "☁️ Cloud Cover", min_value=0.0, value=4.0
)

humidity = st.number_input(
    "💧 Humidity", min_value=0.0, max_value=1.0, value=0.70
)

pressure = st.number_input(
    "🌡️ Pressure", min_value=0.0, value=1.02
)

wind_speed = st.number_input(
    "💨 Wind Speed", min_value=0.0, value=3.0
)

sunshine = st.number_input(
    "☀️ Sunshine", min_value=0.0, value=6.0
)

precipitation = st.number_input(
    "🌧️ Precipitation", min_value=0.0, value=0.0
)

st.divider()

# Prediction
st.header("🔮 Temperature Prediction")

if st.button("🌡️ Predict Temperature", type="primary", use_container_width=True):

    input_data = pd.DataFrame({
        "city": [city],
        "month": [month],
        "cloud_cover": [cloud_cover],
        "humidity": [humidity],
        "pressure": [pressure],
        "wind_speed": [wind_speed],
        "sunshine": [sunshine],
        "precipitation": [precipitation]
    })

    prediction = model.predict(input_data)[0]

    st.success("✅ Prediction Completed Successfully!")

    st.metric(
        label="🌡️ Predicted Average Temperature",
        value=f"{prediction:.2f} °C"
    )

    st.write(f"📍 **Selected City:** {city}")
    st.write(f"📅 **Selected Month:** {month_name}")

    st.balloons()

    st.warning(
        "⚠️ This is an estimated temperature based on historical "
        "data and the weather conditions entered. It is not a "
        "real-time weather forecast."
    )

st.divider()

# About Project
with st.expander("ℹ️ About This Project"):
    st.write("""
    This Weather Prediction System is developed using:

    - Python
    - Pandas
    - Scikit-learn
    - Random Forest Regression
    - Streamlit

    The system predicts temperature using selected weather parameters.
    """)

st.caption("🎓 BCA (AI & Data Science) | Weather Prediction Project")
