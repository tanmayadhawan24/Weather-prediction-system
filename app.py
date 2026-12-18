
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
        #D4E8FA,
        #AFCBE8,
        #F8FCFF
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
    # 7. THREE SMALL TEMPERATURE GRAPHS
    # --------------------------------------------------

    st.header("📊 Temperature Analysis")

    st.write(
        "Visual representation of estimated temperature patterns."
    )

    # Prepare monthly predictions

    monthly_data = pd.DataFrame({
        "city": [city] * 12,
        "year": [int(year)] * 12,
        "month": list(range(1, 13))
    })

    monthly_predictions = model.predict(monthly_data)

    # Prepare city-wise predictions

    comparison_cities = list(
        dict.fromkeys([city] + list(cities)[:7])
    )

    comparison_data = pd.DataFrame({
        "city": comparison_cities,
        "year": [int(year)] * len(comparison_cities),
        "month": [int(month)] * len(comparison_cities)
    })

    city_predictions = model.predict(comparison_data)

    # Prepare three-month comparison

    selected_months = [
        max(1, int(month) - 1),
        int(month),
        min(12, int(month) + 1)
    ]

    three_month_data = pd.DataFrame({
        "city": [city] * 3,
        "year": [int(year)] * 3,
        "month": selected_months
    })

    three_month_predictions = model.predict(three_month_data)

    # Display three compact charts side by side

    graph1, graph2, graph3 = st.columns(3)

    with graph1:
        st.subheader("🌡️ Monthly Trend")

        line_chart_data = pd.DataFrame({
            "Month": month_names,
            "Temperature": monthly_predictions
        })

        st.line_chart(
            line_chart_data.set_index("Month"),
            height=180
        )

    with graph2:
        st.subheader("🏙️ City Comparison")

        bar_chart_data = pd.DataFrame({
            "City": comparison_cities,
            "Temperature": city_predictions
        })

        st.bar_chart(
            bar_chart_data.set_index("City"),
            height=180
        )

    with graph3:
        st.subheader("📅 Nearby Months")

        three_month_names = [
            month_names[m - 1] for m in selected_months
        ]

        three_month_chart = pd.DataFrame({
            "Month": three_month_names,
            "Temperature": three_month_predictions
        })

        st.bar_chart(
            three_month_chart.set_index("Month"),
            height=180
        )

    st.caption(
        "Note: All three graphs display estimated temperatures "
        "generated by the trained machine learning model."
    )

    st.divider()

# --------------------------------------------------
# 8. ABOUT THIS PROJECT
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
# 9. FOOTER
# --------------------------------------------------

st.caption(
    "🌍 Weather Prediction System | "
    "BCA (AI & Data Science) | Machine Learning Project"
)

# --------------------------------------------------
# 10. DISCLAIMER
# --------------------------------------------------

st.warning(
    "⚠️ **Disclaimer**\n\n"
    "The temperature values generated by this system "
    "are estimates based on historical weather data "
    "and may vary from actual measured temperatures.\n\n"
    "This project is developed for educational and "
    "analytical purposes."
)
