
import streamlit as st
import pandas as pd
import joblib

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Weather Prediction System",
    page_icon="🌍",
    layout="wide"
)

# --------------------------------------------------
# 2. MINIMAL CSS STYLING
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #EAF6FF,
        #F8FCFF,
        #DCEEFF
    );
}

h1, h2, h3 {
    color: #173F63;
}

.stButton > button {
    background-color: #245B87;
    color: white;
    border-radius: 8px;
    border: none;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #367EAD;
    color: white;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# 3. LOAD TRAINED MODEL AND CITY LIST
# --------------------------------------------------

@st.cache_resource
def load_model():

    model = joblib.load("weather_model.pkl")
    cities = joblib.load("weather_cities.pkl")

    return model, cities


model, cities = load_model()

# --------------------------------------------------
# 4. PROJECT HEADER
# --------------------------------------------------

st.title("🌍 ☁️ 🌤️ Weather Prediction System")

st.subheader(
    "☁️ Smart Weather Prediction Using Machine Learning"
)

st.info(
    "Welcome to the Weather Prediction System! "
    "Select a city, year and month to estimate the "
    "average temperature using historical weather data."
)

st.divider()

# --------------------------------------------------
# 5. LOCATION DETAILS
# --------------------------------------------------

st.header("📍 Location Details")

st.write(
    "Select the required details to generate "
    "your temperature prediction."
)

col1, col2, col3 = st.columns(3)

with col1:
    city = st.selectbox(
        "🌆 Select City",
        cities
    )

with col2:
    year = st.number_input(
        "📅 Select Year",
        min_value=2000,
        max_value=2050,
        value=2027,
        step=1
    )

with col3:
    month_names = [
        "January", "February", "March", "April",
        "May", "June", "July", "August",
        "September", "October", "November", "December"
    ]

    month_name = st.selectbox(
        "🗓️ Select Month",
        month_names
    )

month = month_names.index(month_name) + 1

st.divider()

# --------------------------------------------------
# 6. TEMPERATURE PREDICTION
# --------------------------------------------------

st.header("🌡️ Temperature Prediction")

st.write(
    "Click below to generate the estimated "
    "average temperature."
)

if st.button(
    "🌤️ Predict Temperature",
    type="primary",
    use_container_width=True
):

    # Prepare input data

    input_data = pd.DataFrame({
        "city": [city],
        "year": [int(year)],
        "month": [int(month)]
    })

    # Generate prediction

    prediction = model.predict(input_data)[0]

    st.success(
        "✅ Prediction Completed Successfully!"
    )

    # Display prediction

    st.metric(
        label="🌡️ Estimated Average Temperature",
        value=f"{prediction:.2f} °C"
    )

    # Prediction details

    st.subheader("📋 Prediction Details")

    detail1, detail2, detail3 = st.columns(3)

    detail1.metric("Selected City", city)
    detail2.metric("Selected Month", month_name)
    detail3.metric("Selected Year", int(year))

    st.divider()

    # --------------------------------------------------
    # 7. MONTHLY TEMPERATURE LINE CHART
    # --------------------------------------------------

    st.header("📈 Monthly Temperature Analysis")

    st.write(
        f"Estimated monthly temperature trend for "
        f"{city} in {int(year)}."
    )

    monthly_data = pd.DataFrame({
        "city": [city] * 12,
        "year": [int(year)] * 12,
        "month": list(range(1, 13))
    })

    monthly_predictions = model.predict(monthly_data)

    line_chart_data = pd.DataFrame({
        "Month": month_names,
        "Estimated Temperature (°C)": monthly_predictions
    })

    st.line_chart(
        line_chart_data.set_index("Month")
    )

    st.divider()

    # --------------------------------------------------
    # 8. CITY-WISE TEMPERATURE BAR CHART
    # --------------------------------------------------

    st.header("📊 City-Wise Temperature Comparison")

    st.write(
        f"Compare estimated temperatures for "
        f"different cities in {month_name} {int(year)}."
    )

    comparison_cities = list(
        dict.fromkeys([city] + list(cities)[:7])
    )

    comparison_data = pd.DataFrame({
        "city": comparison_cities,
        "year": [int(year)] * len(comparison_cities),
        "month": [int(month)] * len(comparison_cities)
    })

    city_predictions = model.predict(comparison_data)

    bar_chart_data = pd.DataFrame({
        "City": comparison_cities,
        "Estimated Temperature (°C)": city_predictions
    })

    st.bar_chart(
        bar_chart_data.set_index("City")
    )

    st.caption(
        "Note: Both charts display machine learning "
        "estimates generated by the trained model."
    )

    st.divider()

# --------------------------------------------------
# 9. ABOUT THIS PROJECT
# --------------------------------------------------

st.header("🌿 About This Project")

st.write(
    "The Weather Prediction System is a machine learning "
    "application that estimates the average temperature "
    "of a selected city using historical weather data."
)

st.subheader("🛠️ Technologies Used")

st.write(
    "Python | Pandas | Scikit-learn | Random Forest "
    "Regression | Streamlit"
)

st.subheader("🎯 Project Objective")

st.write(
    "To analyse historical weather patterns and estimate "
    "average temperatures based on city, year and month."
)

st.subheader("🌱 Future Scope")

st.markdown("""
- Integration with real-time weather APIs.
- Rainfall and weather condition prediction.
- Weather alerts and notifications.
- Smart farming and agricultural applications.
- Support for more cities and countries.
""")

st.divider()

# --------------------------------------------------
# 10. FOOTER
# --------------------------------------------------

st.caption(
    "🌍 Weather Prediction System | "
    "BCA (AI & Data Science) | Machine Learning Project"
)

# --------------------------------------------------
# 11. DISCLAIMER
# --------------------------------------------------

st.warning(
    "⚠️ **Disclaimer**\n\n"
    "The temperature values generated by this system "
    "are estimates based on historical weather data "
    "and may vary from actual measured temperatures.\n\n"
    "This project is developed for educational and "
    "analytical purposes."
)
