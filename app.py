
from datetime import date

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data_loader import (
    load_historical_data,
    get_observation_window,
    get_actual_next_hour,
    SUPPORTED_STATIONS,
)

from prediction_service import (
    generate_forecast,
    concentration_to_category,
    CLASS_NAMES,
    CLASS_COLORS,
)

from live_prediction_service import generate_live_forecast


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="AirSight | PM2.5 Forecasting",
    page_icon="🌬️",
    layout="wide",
    initial_sidebar_state="expanded",
)

TIMEZONE = "Asia/Shanghai"


# ==================================================
# 2. HELPER FUNCTIONS
# ==================================================

def beijing_now():

    return pd.Timestamp.now(
        tz=TIMEZONE
    ).tz_localize(None)


def format_timestamp(value):

    return pd.Timestamp(value).strftime(
        "%Y-%m-%d %H:%M"
    )


def format_measurement(value, unit="", decimals=1):

    if pd.isna(value):
        return "Unavailable"

    return f"{float(value):.{decimals}f} {unit}".strip()


def clear_forecast():

    for key in (
        "forecast_result",
        "forecast_window",
        "forecast_request",
    ):
        st.session_state.pop(key, None)


# ==================================================
# 3. SESSION STATE
# ==================================================

if "auto_attempts" not in st.session_state:

    st.session_state["auto_attempts"] = set()

if "live_error" not in st.session_state:

    st.session_state["live_error"] = None


# ==================================================
# 4. APPLICATION HEADER
# ==================================================

st.markdown('<h1 style="font-size: 80px;">🌬️ AirSight</h1>', unsafe_allow_html=True)

st.markdown(
    "### Intelligent Next-Hour PM2.5 Category Forecasting"
)

st.caption(
    "Machine learning research prototype | "
    "Beijing Multi-Site Air Quality Dataset"
)


# ==================================================
# 5. SIDEBAR CONTROLS
# ==================================================

st.sidebar.markdown(
    '<h1 style="font-size: 30px;">&#127788;&#65039; AirSight Controls</h1>',
    unsafe_allow_html=True
)

mode = st.sidebar.radio(
    "Forecast mode",
    [
        "Historical Replay",
        "Experimental Live Forecast",
    ],
)

is_live = mode == "Experimental Live Forecast"

station = st.sidebar.selectbox(
    "Monitoring station location",
    SUPPORTED_STATIONS,
)

st.sidebar.caption(
    "Beijing local time (UTC+8)"
)

selection_key = (mode, station)

if (
    st.session_state.get("active_selection")
    != selection_key
):

    clear_forecast()

    st.session_state["live_error"] = None

    st.session_state["active_selection"] = (
        selection_key
    )


# ==================================================
# 6. MODE-SPECIFIC CONTROLS
# ==================================================

auto_forecast = False

if is_live:

    st.warning(
        "Experimental Live Forecast — Open-Meteo "
        "model-derived estimates, not direct station "
        "measurements. Live accuracy is not validated."
    )

    auto_forecast = st.sidebar.toggle(
        "Auto Forecast",
        value=False,
        key="auto_forecast_enabled",
        help=(
            "Generate a forecast automatically "
            "for each new Beijing clock hour."
        ),
    )

    if auto_forecast:

        st.sidebar.success(
            "Automatic forecasting enabled"
        )

    else:

        st.sidebar.info(
            "Manual forecasting mode"
        )

    forecast_time = beijing_now().floor("h")

    forecast_button = st.sidebar.button(
        "Fetch Data & Generate Forecast",
        type="primary",
        use_container_width=True,
    )

    st.sidebar.caption(
        "Auto Forecast requires an active "
        "Streamlit session and internet connection."
    )

else:

    st.info(
        "Historical Replay Mode — archived hourly "
        "observations, not live data."
    )

    try:

        with st.spinner(
            "Loading historical observations..."
        ):

            df = load_historical_data()

    except Exception as error:

        st.error(
            f"Unable to load historical data: {error}"
        )

        st.stop()

    selected_date = st.sidebar.date_input(
        "Forecast issuance date",
        value=date(2016, 6, 15),
        min_value=date(2013, 3, 2),
        max_value=date(2017, 2, 28),
    )

    available_hours = list(
        range(
            23
            if selected_date == date(2017, 2, 28)
            else 24
        )
    )

    selected_hour = st.sidebar.selectbox(
        "Forecast issuance hour",
        available_hours,
        index=12,
        format_func=lambda hour: f"{hour:02d}:00",
    )

    forecast_time = (
        pd.Timestamp(selected_date)
        + pd.Timedelta(hours=selected_hour)
    )

    forecast_button = st.sidebar.button(
        "Generate Forecast",
        type="primary",
        use_container_width=True,
    )

    st.sidebar.markdown(
        "**Forecast target**"
    )

    st.sidebar.write(
        format_timestamp(
            forecast_time + pd.Timedelta(hours=1)
        )
    )


st.sidebar.divider()

st.sidebar.caption(
    "Model: Primary CatBoost (M10)\n\n"
    "Forecast horizon: One clock hour\n\n"
    "Supported locations: 12"
)


# ==================================================
# 7. LIVE CLOCK AND COUNTDOWN
# ==================================================

if is_live:

    @st.fragment(run_every="1s")
    def live_clock_panel():

        now = beijing_now()

        current_hour = now.floor("h")

        next_target = (
            current_hour + pd.Timedelta(hours=1)
        )

        active_result = st.session_state.get(
            "forecast_result"
        )

        # Remove expired forecasts.
        if active_result is not None:

            active_target = pd.Timestamp(
                active_result["forecast_target_time"]
            )

            if active_target <= now:

                clear_forecast()

                st.rerun()

        # Trigger one automatic attempt per station
        # and Beijing clock hour.
        current_key = (
            station,
            current_hour.isoformat(),
        )

        if (
            auto_forecast
            and current_key not in
            st.session_state["auto_attempts"]
        ):

            st.rerun()

        remaining_seconds = max(
            0,
            int(
                (next_target - now).total_seconds()
            ),
        )

        minutes, seconds = divmod(
            remaining_seconds,
            60,
        )

        clock_col, countdown_col = st.columns(2)

        with clock_col:

            with st.container(border=True):

                st.caption("LIVE BEIJING CLOCK")

                st.title(
                    now.strftime("%H:%M:%S")
                )

                st.caption(
                    now.strftime("%A, %d %B %Y")
                    + " | UTC+8"
                )

        with countdown_col:

            with st.container(border=True):

                st.caption(
                    "FORECAST TARGET COUNTDOWN"
                    if active_result is not None
                    else "NEXT CLOCK HOUR COUNTDOWN"
                )

                st.title(
                    f"{minutes:02d}:{seconds:02d}"
                )

                st.caption(
                    "Target: "
                    + format_timestamp(next_target)
                )

        st.caption(
            "Current input hour: "
            + format_timestamp(current_hour)
            + " | Next target: "
            + format_timestamp(next_target)
        )

        if auto_forecast:

            st.caption(
                "Auto Forecast: ON — one automatic "
                "attempt per location and hour."
            )

    # The fragment is rendered after forecast processing.


# ==================================================
# 8. FORECAST REQUEST MANAGEMENT
# ==================================================

request_key = (
    mode,
    station,
    forecast_time.isoformat(),
)

if (
    st.session_state.get("forecast_request")
    != request_key
):

    clear_forecast()

automatic_request = False

if is_live:

    auto_key = (
        station,
        forecast_time.isoformat(),
    )

    # Keep only recent attempt records.
    cutoff = (
        forecast_time - pd.Timedelta(days=2)
    )

    st.session_state["auto_attempts"] = {
        key
        for key in st.session_state["auto_attempts"]
        if pd.Timestamp(key[1]) >= cutoff
    }

    if (
        auto_forecast
        and auto_key not in
        st.session_state["auto_attempts"]
    ):

        automatic_request = True


# ==================================================
# 9. FORECAST GENERATION
# ==================================================


if forecast_button:
    import streamlit.components.v1 as components

    components.html(
        '''
        <script>
        const parentWindow = window.parent;

        if (parentWindow.matchMedia("(max-width: 576px)").matches) {
            const sidebar = parentWindow.document.querySelector(
                '[data-testid="stSidebar"][data-collapsed="false"]'
            );

            if (sidebar) {
                const closeButton = sidebar.querySelector(
                    '[data-testid="stSidebarCollapseButton"] button'
                );

                if (closeButton) {
                    closeButton.click();
                }
            }
        }
        </script>
        ''',
        height=0,
        width=0
    )

if forecast_button or automatic_request:


    clear_forecast()

    st.session_state["live_error"] = None

    if is_live:

        # Record the attempt before calling the API.
        # This prevents automatic retry loops.
        st.session_state["auto_attempts"].add(
            auto_key
        )

    try:

        with st.spinner(
            "Fetching API data and generating forecast..."
            if is_live
            else "Generating historical forecast..."
        ):

            if is_live:

                result, observations = (
                    generate_live_forecast(station)
                )

                forecast_time = pd.Timestamp(
                    result["forecast_issuance_time"]
                )

                request_key = (
                    mode,
                    station,
                    forecast_time.isoformat(),
                )

                st.session_state["auto_attempts"].add(
                    (
                        station,
                        forecast_time.isoformat(),
                    )
                )

            else:

                result = generate_forecast(
                    df,
                    station,
                    forecast_time,
                )

                observations = get_observation_window(
                    df,
                    station,
                    forecast_time,
                )

        st.session_state["forecast_result"] = (
            result
        )

        st.session_state["forecast_window"] = (
            observations
        )

        st.session_state["forecast_request"] = (
            request_key
        )

    except Exception as error:

        clear_forecast()

        if is_live:

            st.session_state["live_error"] = (
                str(error)
            )

        else:

            st.error(
                f"Forecast generation failed: {error}"
            )


# ==================================================
# 10. DISPLAY LIVE CLOCK
# ==================================================

if is_live:

    live_clock_panel()

    if st.session_state["live_error"]:

        st.error(
            "Live forecast failed: "
            + st.session_state["live_error"]
        )

        st.info(
            "Use Fetch Data & Generate Forecast "
            "to retry manually. Automatic mode "
            "will attempt again in the next hour."
        )


# ==================================================
# 11. RETRIEVE ACTIVE FORECAST
# ==================================================

result = st.session_state.get(
    "forecast_result"
)

if (
    result is None
    or st.session_state.get("forecast_request")
    != request_key
):

    if is_live:

        st.info(
            "Select a location and generate a forecast, "
            "or enable Auto Forecast."
        )

    else:

        st.info(
            "Select a station, date and hour, "
            "then click Generate Forecast."
        )

    st.stop()


observations = st.session_state[
    "forecast_window"
]

if is_live:

    target = pd.Timestamp(
        result["forecast_target_time"]
    )

    if target <= beijing_now():

        clear_forecast()

        st.rerun()


# ==================================================
# 12. PRIMARY FORECAST RESULT
# ==================================================

category = result["predicted_category"]

category_color = CLASS_COLORS[category]

max_probability = result[
    "max_predicted_probability"
]

st.subheader(
    "Next-Hour PM2.5 Forecast"
)

with st.container(border=True):

    st.caption(
        "PREDICTED CONCENTRATION CATEGORY"
    )

    st.markdown(
        f"""
        <div style="
            color: {category_color};
            font-size: 42px;
            font-weight: 700;
            padding: 5px 0 15px 0;
        ">
            {category}
        </div>
        """,
        unsafe_allow_html=True,
    )

    a, b, c = st.columns(3)

    a.metric(
        "Maximum Model Probability",
        f"{max_probability * 100:.2f}%",
    )

    b.metric(
        "Forecast Target",
        format_timestamp(
            result["forecast_target_time"]
        ),
    )

    c.metric(
        "Location",
        result["station"],
    )

    st.progress(
        float(max_probability)
    )

    st.caption(
        "Model probabilities are uncalibrated. "
        "They are not guaranteed confidence "
        "or measured live accuracy."
    )


# ==================================================
# 13. CURRENT CONDITIONS
# ==================================================

if is_live:

    st.subheader(
        "Current API-Estimated Conditions"
    )

    x, y, z = st.columns(3)

    x.metric(
        "Current PM2.5 Estimate",
        format_measurement(
            result["current_pm25_estimate"],
            "µg/m³",
        ),
    )

    y.metric(
        "Current Estimated Category",
        result["current_estimated_category"]
        or "Unavailable",
    )

    z.metric(
        "Minutes to Target at Generation",
        f"{result['minutes_until_target']:.2f}",
    )

    st.caption(
        "Generated at: "
        + pd.Timestamp(
            result["generated_at"]
        ).strftime("%Y-%m-%d %H:%M:%S")
        + " | Beijing local time"
    )

    st.caption(
        "Input hour: "
        + format_timestamp(
            result["forecast_issuance_time"]
        )
    )

    st.caption(
        "Data source: Open-Meteo | "
        "Model-derived gridded estimates"
    )


# ==================================================
# 14. APPLICATION OVERVIEW
# ==================================================

st.divider()

m1, m2, m3, m4 = st.columns(4)

m1.metric(
    "Supported Locations",
    12,
)

m2.metric(
    "Data Source"
    if is_live
    else "Historical Observations",
    "Open-Meteo"
    if is_live
    else f"{len(df):,}",
)

m3.metric(
    "Forecast Horizon",
    "1 Hour",
)

m4.metric(
    "Forecasting Model",
    "CatBoost",
)


# ==================================================
# 15. INPUT DATA QUALITY
# ==================================================

st.subheader(
    "Input Data Quality"
)

quality_warnings = result[
    "input_quality_warnings"
]

if quality_warnings:

    for warning in quality_warnings:

        st.warning(warning)

else:

    st.success(
        "No input quality warnings were reported "
        "by the inference backend."
    )

if is_live:

    q1, q2 = st.columns(2)

    q1.metric(
        "Input Records",
        result["input_record_count"],
    )

    q2.metric(
        "Missing Input Values",
        result["missing_input_values"],
    )

    st.caption(
        "Input quality checks do not establish "
        "sensor accuracy or source model freshness."
    )


# ==================================================
# 16. CLASS PROBABILITY DISTRIBUTION
# ==================================================

st.subheader(
    "Category Probability Distribution"
)

probability_df = pd.DataFrame({
    "Category": CLASS_NAMES,
    "Probability": [
        result["class_probabilities"][name] * 100
        for name in CLASS_NAMES
    ],
})

probability_fig = px.bar(
    probability_df,
    x="Probability",
    y="Category",
    orientation="h",
    color="Category",
    color_discrete_map=CLASS_COLORS,
    category_orders={
        "Category": CLASS_NAMES
    },
    text_auto=".4f",
)

probability_fig.update_layout(
    template="plotly_dark",
    showlegend=False,
    height=360,
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    xaxis_title="Model probability (%)",
    yaxis_title=None,
    margin=dict(
        l=10,
        r=30,
        t=15,
        b=20,
    ),
)

probability_fig.update_xaxes(
    range=[0, 110]
)

probability_fig.update_yaxes(
    autorange="reversed"
)

probability_fig.update_traces(
    textposition="outside",
    cliponaxis=False,
    hovertemplate=(
        "%{y}: %{x:.4f}%<extra></extra>"
    ),
)

st.plotly_chart(
    probability_fig,
    use_container_width=True,
)


# ==================================================
# 17. PM2.5 INPUT TREND
# ==================================================

current = observations.iloc[-1]

st.subheader(
    "API-Estimated PM2.5 Trend"
    if is_live
    else "Historical PM2.5 Trend"
)

st.caption(
    "Current input hour and previous 24 hours. "
    "No target-hour values are used as inputs."
)

trend_fig = go.Figure()

trend_fig.add_trace(
    go.Scatter(
        x=observations["datetime"],
        y=observations["PM2.5"],
        mode="lines+markers",
        name=(
            "Estimated PM2.5"
            if is_live
            else "Observed PM2.5"
        ),
        line=dict(
            color="#2DD4BF",
            width=3,
        ),
        marker=dict(size=5),
        connectgaps=False,
        hovertemplate=(
            "%{x|%Y-%m-%d %H:%M}<br>"
            "PM2.5: %{y:.1f} µg/m³"
            "<extra></extra>"
        ),
    )
)

trend_fig.update_layout(
    template="plotly_dark",
    height=350,
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    xaxis_title="Beijing local time",
    yaxis_title="PM2.5 (µg/m³)",
    margin=dict(
        l=10,
        r=10,
        t=15,
        b=20,
    ),
)

st.plotly_chart(
    trend_fig,
    use_container_width=True,
)


# ==================================================
# 18. POLLUTANT VALUES
# ==================================================

st.subheader(
    "Pollutant Estimates at Input Hour"
    if is_live
    else "Pollutant Observations at Issuance"
)

pollutants = [
    "PM2.5",
    "PM10",
    "SO2",
    "NO2",
    "CO",
    "O3",
]

pollutant_columns = st.columns(3)

for index, pollutant in enumerate(pollutants):

    pollutant_columns[index % 3].metric(
        pollutant,
        format_measurement(
            current[pollutant],
            "µg/m³",
        ),
    )


# ==================================================
# 19. WEATHER VALUES
# ==================================================

st.subheader(
    "Weather Estimates at Input Hour"
    if is_live
    else "Weather Observations at Issuance"
)

weather_items = [
    ("Temperature", "TEMP", "°C"),
    ("Pressure", "PRES", "hPa"),
    ("Dew Point", "DEWP", "°C"),
    ("Rainfall", "RAIN", "mm"),
    ("Wind Speed", "WSPM", "m/s"),
]

weather_columns = st.columns(3)

for index, (label, column, unit) in enumerate(
    weather_items
):

    weather_columns[index % 3].metric(
        label,
        format_measurement(
            current[column],
            unit,
        ),
    )

weather_columns[2].metric(
    "Wind Direction",
    "Unknown"
    if pd.isna(current["wd"])
    else str(current["wd"]),
)


# ==================================================
# 20. HISTORICAL OUTCOME COMPARISON
# ==================================================

if not is_live:

    st.divider()

    st.subheader(
        "Historical Outcome Comparison"
    )

    st.caption(
        "The actual next-hour measurement is retrieved "
        "after prediction. It is not a model input."
    )

    actual_value = get_actual_next_hour(
        df,
        station,
        forecast_time,
    )

    actual_category = concentration_to_category(
        actual_value
    )

    with st.container(border=True):

        x, y, z = st.columns(3)

        x.metric(
            "Predicted Category",
            category,
        )

        y.metric(
            "Actual PM2.5",
            format_measurement(
                actual_value,
                "µg/m³",
            ),
        )

        z.metric(
            "Actual Category",
            actual_category or "Unavailable",
        )

        if actual_category is None:

            st.warning(
                "Actual next-hour measurement "
                "is unavailable."
            )

        elif actual_category == category:

            st.success(
                "Forecast category matches "
                "the historical outcome."
            )

        else:

            st.warning(
                "Forecast category differs "
                "from the historical outcome."
            )

    st.caption(
        "A single historical example does not "
        "establish overall model accuracy."
    )

    if forecast_time < pd.Timestamp(
        "2016-07-24 20:00:00"
    ):

        st.caption(
            "Selected issuance precedes the "
            "chronological holdout period."
        )

    else:

        st.caption(
            "Selected issuance is within the previously "
            "evaluated chronological holdout time range."
        )

else:

    st.info(
        "Actual next-hour station measurements "
        "are not available in Live Mode. "
        "No live accuracy comparison is made."
    )


# ==================================================
# 21. RESEARCH MODEL PERFORMANCE
# ==================================================

st.divider()

st.subheader(
    "Research Model Performance — Historical Evaluation"
)

if is_live:

    st.warning(
        "Historical evaluation metrics do not "
        "measure live-mode accuracy."
    )

st.caption(
    "Final CatBoost evaluation on 61,827 observations "
    "from the previously evaluated chronological holdout."
)

m1, m2, m3, m4 = st.columns(4)

m1.metric(
    "Accuracy",
    "85.19%",
)

m2.metric(
    "Macro F1",
    "81.55%",
)

m3.metric(
    "Severe Recall",
    "90.67%",
)

m4.metric(
    "High Pollution Recall",
    "93.28%",
)

with st.expander(
    "Model evaluation details"
):

    st.markdown(
        """
        - **Model:** Primary CatBoost (M10)
        - **Input features:** 23
        - **Boosting iterations:** 505
        - **Forecast horizon:** One hour
        - **Time-series CV folds:** 5
        - **Mean CV Macro F1:** 79.65%
        - **Holdout Macro F1:** 81.55%
        - **Persistence baseline Macro F1:** 79.83%
        - **Holdout Macro F1 improvement:** 1.71 percentage points
        - **Severe pollution onset recall:** 25.41%
        - **Holdout status:** Previously evaluated chronological holdout
        """
    )


# ==================================================
# 22. PM2.5 CATEGORY DEFINITIONS
# ==================================================

with st.expander(
    "PM2.5 Concentration Categories"
):

    category_table = pd.DataFrame({
        "Category": CLASS_NAMES,
        "Hourly PM2.5 concentration (µg/m³)": [
            "≤ 35",
            "> 35 to 75",
            "> 75 to 115",
            "> 115 to 150",
            "> 150 to 250",
            "> 250",
        ],
    })

    st.dataframe(
        category_table,
        hide_index=True,
        use_container_width=True,
    )

    st.caption(
        "These categories adapt Chinese 24-hour "
        "PM2.5 concentration breakpoints to hourly "
        "research forecasting. They are not official AQI."
    )


# ==================================================
# 23. IMPORTANT LIMITATIONS
# ==================================================

st.divider()

st.subheader(
    "Important Limitations"
)

st.warning(
    result["interpretation_warning"]
)

if is_live:

    st.warning(
        result["live_interpretation_warning"]
    )

    st.caption(
        "Station identifiers are geographic proxies. "
        "API estimates may differ from training "
        "measurements. Source model generation time "
        "has not been verified."
    )

    st.caption(
        "Automatic forecasting runs only while "
        "the Streamlit session remains active."
    )

else:

    st.caption(
        "Historical replay uses archived observations."
    )

st.markdown(
    """
    - Forecasts are restricted to 12 Beijing locations.
    - Sudden pollution onset detection remains limited.
    - Model probabilities have not been calibrated.
    - The chronological holdout was previously evaluated.
    - This prototype has not been validated for live deployment.
    """
)


# ==================================================
# 24. APPLICATION FOOTER
# ==================================================

st.caption(
    "AirSight | University Machine Learning Research Project"
)
