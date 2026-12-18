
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

    # GRAPH 2: TEMPERATURE DONUT CHART

    with graph2:

        st.subheader("🍩 Temperature Donut Chart")

        minimum_temp = -20
        maximum_temp = 60

        # Convert prediction into a display percentage

        temperature_percentage = (
            (float(prediction) - minimum_temp)
            / (maximum_temp - minimum_temp)
        ) * 100

        temperature_percentage = max(
            0,
            min(temperature_percentage, 100)
        )

        remaining_percentage = 100 - temperature_percentage

        donut = go.Figure(data=[go.Pie(
            labels=[
                "Predicted Temperature",
                "Remaining Scale"
            ],
            values=[
                temperature_percentage,
                remaining_percentage
            ],
            hole=0.70,
            marker=dict(
                colors=["#245B87", "#D4E8FA"],
                line=dict(color="#F8FCFF", width=2)
            ),
            textinfo="none",
            hovertemplate="%{label}<extra></extra>"
        )])

        donut.update_layout(
            height=200,
            showlegend=False,
            margin=dict(l=5, r=5, t=15, b=5),
            paper_bgcolor="rgba(0,0,0,0)",
            annotations=[
                dict(
                    text=f"<b>{prediction:.2f}°C</b>",
                    x=0.5,
                    y=0.5,
                    font=dict(
                        size=21,
                        color="#173F63"
                    ),
                    showarrow=False
                )
            ]
        )

        st.plotly_chart(
            donut,
            use_container_width=True
        )

        st.caption(
            "Predicted temperature on a -20°C to 60°C display scale."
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
