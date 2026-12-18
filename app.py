
import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go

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
    # 7. THREE TEMPERATURE VISUALIZATIONS
    # --------------------------------------------------

    st.header("📊 Temperature Analysis")

    st.write(
        f"Visual representation of the predicted temperature "
        f"for {city} in {month_name} {int(year)}."
    )

    graph1, graph2, graph3 = st.columns(3)

    # GRAPH 1: TEMPERATURE SPEEDOMETER GAUGE

    with graph1:

        st.subheader("🌡️ Temperature Gauge")

        gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=float(prediction),
            number={
                "suffix": " °C",
                "font": {"size": 22, "color": "#173F63"}
            },
            gauge={
                "axis": {
                    "range": [-20, 60],
                    "tickwidth": 1
                },
                "bar": {"color": "#245B87"},
                "bgcolor": "#EAF6FF",
                "borderwidth": 1,
                "bordercolor": "#AFCBE8",
                "steps": [
                    {"range": [-20, 10], "color": "#DCEEFF"},
                    {"range": [10, 25], "color": "#BFDDF5"},
                    {"range": [25, 40], "color": "#8DBCE2"},
                    {"range": [40, 60], "color": "#5B91BD"}
                ]
            }
        ))

        gauge.update_layout(
            height=200,
            margin=dict(l=10, r=10, t=25, b=10),
            paper_bgcolor="rgba(0,0,0,0)"
        )

        st.plotly_chart(
            gauge,
            use_container_width=True
        )

    # GRAPH 2: DIGITAL THERMOMETER

    with graph2:

        st.subheader("🌡️ Digital Thermometer")

        minimum_temp = -20
        maximum_temp = 60

        thermometer_value = max(
            minimum_temp,
            min(float(prediction), maximum_temp)
        )

        thermometer = go.Figure()

        # Thermometer outer tube

        thermometer.add_shape(
            type="rect",
            x0=0.42, x1=0.58,
            y0=0.10, y1=0.85,
            line=dict(color="#245B87", width=3),
            fillcolor="#EAF6FF"
        )

        # Temperature filling

        fill_height = (
            (thermometer_value - minimum_temp)
            / (maximum_temp - minimum_temp)
        )

        thermometer.add_shape(
            type="rect",
            x0=0.45, x1=0.55,
            y0=0.10,
            y1=0.10 + (0.75 * fill_height),
            line=dict(width=0),
            fillcolor="#367EAD"
        )

        # Thermometer bulb

        thermometer.add_shape(
            type="circle",
            x0=0.36, x1=0.64,
            y0=0.00, y1=0.20,
            line=dict(color="#245B87", width=2),
            fillcolor="#367EAD"
        )

        # Temperature labels

        thermometer.add_annotation(
            x=0.72,
            y=0.85,
            text="60°C",
            showarrow=False,
            font=dict(size=10, color="#173F63")
        )

        thermometer.add_annotation(
            x=0.72,
            y=0.10,
            text="-20°C",
            showarrow=False,
            font=dict(size=10, color="#173F63")
        )

        thermometer.add_annotation(
            x=0.5,
            y=0.98,
            text=f"<b>{prediction:.2f} °C</b>",
            showarrow=False,
            font=dict(size=17, color="#173F63")
        )

        thermometer.update_layout(
            height=200,
            xaxis=dict(
                range=[0, 1],
                visible=False,
                fixedrange=True
            ),
            yaxis=dict(
                range=[0, 1],
                visible=False,
                fixedrange=True
            ),
            margin=dict(l=5, r=5, t=25, b=5),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )

        st.plotly_chart(
            thermometer,
            use_container_width=True
        )

    # GRAPH 3: TEMPERATURE INDICATOR

    with graph3:

        st.subheader("📈 Temperature Indicator")

        temperature_bar = pd.DataFrame({
            "Selected Month": [float(prediction)]
        })

        st.bar_chart(
            temperature_bar,
            height=200,
            horizontal=True
        )

        st.caption(
            f"{month_name}: {prediction:.2f} °C"
        )

    st.caption(
        "Note: All three visualizations represent the same "
        "estimated temperature generated by the trained model."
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
