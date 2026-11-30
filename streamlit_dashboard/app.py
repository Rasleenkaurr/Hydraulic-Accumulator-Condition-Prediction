from pathlib import Path
import base64

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Hydraulic Condition Intelligence",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. FILE PATHS
# ============================================================

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
ASSET_DIR = APP_DIR / "assets"

SENSOR_FILE = DATA_DIR / "Sensor_Data.csv"
MODEL_FILE = DATA_DIR / "Model_Comparison.csv"
PREDICTION_FILE = DATA_DIR / "Final_Predictions.csv"
IMPORTANCE_FILE = DATA_DIR / "Feature_Importance.csv"
IMAGE_FILE = ASSET_DIR / "hydraulic_accumulator.png"


# ============================================================
# 3. VERIFIED PROJECT INFORMATION
# ============================================================

TOTAL_CYCLES = 2205
TOTAL_FEATURES = 80
ORIGINAL_FEATURES = 84

TRAINING_CYCLES = 1664
TEST_CYCLES = 541

# The project has FOUR condition classes only.
CONDITION_CLASSES = [90, 100, 115, 130]

CONDITION_COUNTS = {
    90: 808,
    100: 399,
    115: 399,
    130: 599
}

FINAL_TEST_METRICS = {
    "Accuracy": 28.84,
    "Macro Precision": 20.95,
    "Macro Recall": 28.13,
    "Macro F1": 22.34
}

TRAINING_ACCURACY = 81.43
TRAINING_MACRO_F1 = 78.67

SENSOR_GROUPS = {
    "Pressure": ["PS1", "PS2", "PS3", "PS4", "PS5", "PS6"],
    "Temperature": ["TS1", "TS2", "TS3", "TS4"],
    "Flow": ["FS1", "FS2"],
    "Vibration": ["VS1"],
    "Motor Power": ["EPS1"]
}

# Preferred display order for available sensor statistics.
STATISTIC_ORDER = [
    "mean",
    "std",
    "min",
    "max",
    "range",
    "rms"
]


# ============================================================
# 4. INDUSTRIAL DARK THEME
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --background: #0b1116;
    --panel: #111b23;
    --border: #263640;
    --cyan: #39c6d6;
    --amber: #f0aa4b;
    --text: #e7eef2;
    --muted: #91a2ad;
}

html, body, [class*="css"] {
    font-family: 'Manrope', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 80% 0%, #152934 0%, transparent 32%),
        #0b1116;
    color: var(--text);
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: #0e171e;
    border-right: 1px solid #263640;
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.4rem;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    background: #121f28;
    border: 1px solid #263640;
    border-radius: 9px;
    padding: 11px 13px;
    margin-bottom: 7px;
    transition: 0.2s ease;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    border-color: #39c6d6;
    background: #172b35;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    background: #17323a;
    border-color: #39c6d6;
}

[data-testid="stMetric"] {
    background: #111b23;
    border: 1px solid #263640;
    border-radius: 12px;
    padding: 17px 18px;
}

[data-testid="stMetricLabel"] {
    color: #91a2ad;
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 1px;
}

[data-testid="stMetricValue"] {
    color: #e7eef2;
    font-weight: 800;
}

h1, h2, h3 {
    color: #e7eef2 !important;
    font-family: 'Manrope', sans-serif !important;
}

p, li {
    color: #b7c5cc;
}

.main-title {
    font-size: 2rem;
    font-weight: 800;
    letter-spacing: 1.5px;
    color: #eaf3f6;
    margin-bottom: 4px;
}

.main-subtitle {
    color: #91a2ad;
    font-size: 0.9rem;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}

.eyebrow {
    color: #39c6d6;
    font-family: 'DM Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 8px;
}

.hero {
    background: linear-gradient(110deg, #111b23, #142b35);
    background-size: cover;
    background-position: center;
    background-repeat: no-repeat;
    border: 1px solid #2a424e;
    border-radius: 16px;
    padding: 30px;
    margin: 12px 0 24px 0;
    position: relative;
    overflow: hidden;
}

.hero h1 {
    font-size: 2rem;
    margin: 0;
    line-height: 1.25;
}

.hero p {
    max-width: 720px;
    line-height: 1.7;
    margin-top: 12px;
    margin-bottom: 0;
}

.status-line {
    display: inline-block;
    background: rgba(57,198,214,0.10);
    color: #65dce7;
    border: 1px solid rgba(57,198,214,0.3);
    border-radius: 30px;
    padding: 6px 12px;
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 1px;
    margin-bottom: 16px;
}

.section-label {
    color: #39c6d6;
    font-family: 'DM Mono', monospace;
    font-size: 0.75rem;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin: 20px 0 10px 0;
}

.info-card {
    background: #111b23;
    border: 1px solid #263640;
    border-radius: 12px;
    padding: 18px;
    height: 100%;
}

.info-card h4 {
    color: #e7eef2;
    margin: 0 0 8px 0;
    font-size: 1rem;
}

.info-card p {
    color: #91a2ad;
    font-size: 0.86rem;
    line-height: 1.6;
    margin: 0;
}

.interpretation {
    background: #111e27;
    border-left: 3px solid #39c6d6;
    border-radius: 5px;
    padding: 15px 18px;
    margin: 10px 0 22px 0;
    color: #b7c5cc;
    font-size: 0.88rem;
    line-height: 1.7;
}

.interpretation strong {
    color: #65dce7;
}

.warning-note {
    background: #251f17;
    border-left: 3px solid #f0aa4b;
    border-radius: 5px;
    padding: 15px 18px;
    margin: 10px 0 22px 0;
    color: #d6c5aa;
    font-size: 0.88rem;
    line-height: 1.7;
}

.footer {
    border-top: 1px solid #263640;
    padding-top: 15px;
    margin-top: 35px;
    color: #71838e;
    font-family: 'DM Mono', monospace;
    font-size: 0.68rem;
    letter-spacing: 1px;
    text-align: center;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #263640;
    border-radius: 10px;
    overflow: hidden;
}

.stButton button, .stDownloadButton button {
    background: #17323a;
    color: #e7eef2;
    border: 1px solid #39c6d6;
    border-radius: 8px;
}

.stButton button:hover, .stDownloadButton button:hover {
    background: #204651;
    color: white;
    border-color: #65dce7;
}

hr {
    border-color: #263640;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# 5. LOAD PROJECT DATA
# ============================================================

@st.cache_data
def load_csv(path):
    if not path.exists():
        return None

    try:
        return pd.read_csv(path)
    except Exception:
        return None


sensor_df = load_csv(SENSOR_FILE)
model_df = load_csv(MODEL_FILE)
prediction_df = load_csv(PREDICTION_FILE)
importance_df = load_csv(IMPORTANCE_FILE)


# ============================================================
# 6. DATA VALIDATION
# ============================================================

def check_columns(df, required):
    return (
        df is not None
        and all(col in df.columns for col in required)
    )


sensor_valid = check_columns(
    sensor_df,
    ["Cycle", "Accumulator_Condition"]
)

model_valid = check_columns(
    model_df,
    ["Model", "Accuracy", "Macro F1"]
)

prediction_valid = check_columns(
    prediction_df,
    ["Actual_Condition", "Predicted_Condition"]
)

importance_valid = check_columns(
    importance_df,
    ["Feature", "Importance"]
)


# ============================================================
# 7. REUSABLE FUNCTIONS
# ============================================================

def section_heading(label, title, description=None):
    st.markdown(
        f"""
        <div class="section-label">{label}</div>
        <h2 style="margin-top:0;">{title}</h2>
        """,
        unsafe_allow_html=True
    )

    if description:
        st.caption(description)


def info_card(title, description):
    st.markdown(
        f"""
        <div class="info-card">
            <h4>{title}</h4>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


def interpretation(text):
    st.markdown(
        f"""
        <div class="interpretation">
            <strong>HOW TO INTERPRET:</strong><br>
            {text}
        </div>
        """,
        unsafe_allow_html=True
    )


def warning_note(text):
    st.markdown(
        f"""
        <div class="warning-note">
            <strong>IMPORTANT:</strong><br>
            {text}
        </div>
        """,
        unsafe_allow_html=True
    )


def style_chart(fig, height=360):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Manrope",
            color="#b7c5cc",
            size=11
        ),
        margin=dict(l=15, r=15, t=35, b=15),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            orientation="h",
            y=1.12
        ),
        xaxis=dict(
            gridcolor="#263640",
            zerolinecolor="#263640"
        ),
        yaxis=dict(
            gridcolor="#263640",
            zerolinecolor="#263640"
        )
    )

    return fig


def format_percentage(value):
    try:
        value = float(value)

        if abs(value) <= 1.5:
            return value * 100

        return value

    except (ValueError, TypeError):
        return np.nan


def get_sensor_columns(df):
    excluded = {
        "Cycle",
        "Accumulator_Condition",
        "Actual_Condition",
        "Predicted_Condition"
    }

    return [
        col for col in df.columns
        if col not in excluded
        and pd.api.types.is_numeric_dtype(df[col])
    ]


# ------------------------------------------------------------
# HYDRAULIC IMAGE BACKGROUND
# ------------------------------------------------------------

def get_hydraulic_hero_style():
    """
    Uses hydraulic_accumulator.png as the hero background.
    Falls back to the original CSS gradient if the image is missing.
    """

    if IMAGE_FILE.is_file():

        try:
            encoded_image = base64.b64encode(
                IMAGE_FILE.read_bytes()
            ).decode("utf-8")

            return (
                "background-image: "
                "linear-gradient(90deg, "
                "rgba(11,17,22,0.96) 0%, "
                "rgba(11,17,22,0.84) 55%, "
                "rgba(11,17,22,0.48) 100%), "
                f"url('data:image/png;base64,{encoded_image}'); "
                "background-size: cover; "
                "background-position: center; "
                "background-repeat: no-repeat;"
            )

        except OSError:
            return ""

    return ""


# ------------------------------------------------------------
# SENSOR FEATURE MAPPING
# ------------------------------------------------------------

def get_sensor_feature_map(df):
    """
    Organises the existing sensor feature columns by group,
    sensor and statistic.

    Example:
        Pressure
            PS1
                mean -> PS1_mean
                std  -> PS1_std
                min  -> PS1_min
                max  -> PS1_max

    Only features actually present in Sensor_Data.csv are included.
    """

    sensor_columns = get_sensor_columns(df)

    feature_map = {}

    for group_name, sensors in SENSOR_GROUPS.items():

        group_features = {}

        for sensor_name in sensors:

            matching_features = {}

            prefix = f"{sensor_name}_"

            for column in sensor_columns:

                column_name = str(column)

                if column_name.upper().startswith(prefix.upper()):

                    statistic = column_name[len(prefix):].strip().lower()

                    if statistic:
                        matching_features[statistic] = column

            if matching_features:
                group_features[sensor_name] = matching_features

        if group_features:
            feature_map[group_name] = group_features

    return feature_map


def get_available_statistics(statistics_map):
    """
    Return available statistics in a consistent order.
    Additional statistics are retained rather than discarded.
    """

    options = [
        stat for stat in STATISTIC_ORDER
        if stat in statistics_map
    ]

    additional = sorted([
        stat for stat in statistics_map
        if stat not in options
    ])

    return options + additional


# ------------------------------------------------------------
# CONDITION DISTRIBUTION
# ------------------------------------------------------------

def condition_distribution(df):

    actual_conditions = pd.to_numeric(
        df["Accumulator_Condition"],
        errors="coerce"
    ).dropna().astype(int)

    counts = (
        actual_conditions
        .value_counts()
        .reindex(CONDITION_CLASSES, fill_value=0)
    )

    return pd.DataFrame({
        "Condition": [str(condition) for condition in CONDITION_CLASSES],
        "Cycles": counts.values
    })


def get_unexpected_conditions(actual_values, predicted_values=None):

    actual_values = pd.to_numeric(
        pd.Series(actual_values),
        errors="coerce"
    ).dropna().astype(int)

    observed = set(actual_values.unique())

    if predicted_values is not None:

        predicted_values = pd.to_numeric(
            pd.Series(predicted_values),
            errors="coerce"
        ).dropna().astype(int)

        observed.update(predicted_values.unique())

    return sorted(observed - set(CONDITION_CLASSES))


# ------------------------------------------------------------
# CLASS-WISE METRICS
# ------------------------------------------------------------

def calculate_class_metrics(df):

    actual = pd.to_numeric(
        df["Actual_Condition"],
        errors="coerce"
    )

    predicted = pd.to_numeric(
        df["Predicted_Condition"],
        errors="coerce"
    )

    valid = pd.DataFrame({
        "Actual": actual,
        "Predicted": predicted
    }).dropna().copy()

    valid["Actual"] = valid["Actual"].astype(int)
    valid["Predicted"] = valid["Predicted"].astype(int)

    rows = []

    # Always calculate the four project classes.
    for cls in CONDITION_CLASSES:

        true_positive = (
            (valid["Actual"] == cls)
            & (valid["Predicted"] == cls)
        ).sum()

        actual_count = (valid["Actual"] == cls).sum()

        predicted_count = (valid["Predicted"] == cls).sum()

        recall = (
            true_positive / actual_count
            if actual_count else 0
        )

        precision = (
            true_positive / predicted_count
            if predicted_count else 0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        rows.append({
            "Condition": cls,
            "Precision (%)": precision * 100,
            "Recall (%)": recall * 100,
            "F1 Score (%)": f1 * 100,
            "Samples": int(actual_count)
        })

    return pd.DataFrame(rows), valid


# ============================================================
# 8. SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div style="padding:8px 4px 20px 4px;">
            <div style="font-size:2rem;">⚙️</div>
            <div style="font-size:0.82rem;font-weight:800;
                        letter-spacing:1.5px;color:#e7eef2;">
                HYDRAULIC SYSTEMS
            </div>
            <div style="font-size:0.65rem;color:#39c6d6;
                        letter-spacing:1.5px;margin-top:4px;">
                CONDITION INTELLIGENCE
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.markdown(
        '<div class="eyebrow">NAVIGATION / 05 MODULES</div>',
        unsafe_allow_html=True
    )

    page = st.radio(
        "Navigate",
        [
            "Overview",
            "Sensor Explorer",
            "Model Performance",
            "Predictions",
            "Project Details"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown(
        """
        <div style="font-size:0.7rem;color:#91a2ad;line-height:1.8;">
            <div class="eyebrow">SYSTEM INFORMATION</div>
            <div>DATASET: UCI HYDRAULIC SYSTEM</div>
            <div>RECORDS: 2,205 CYCLES</div>
            <div>FEATURES: 80 SELECTED</div>
            <div style="color:#39c6d6;margin-top:10px;">
                ● LOCAL DATA MODE
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")
    st.caption("HYDRAULIC CONDITION PREDICTION")
    st.caption("Academic Project | 2026")


# ============================================================
# 9. COMMON HEADER
# ============================================================

st.markdown(
    """
    <div style="margin-bottom:18px;">
        <div class="eyebrow">INDUSTRIAL MONITORING / DATA ANALYTICS</div>
        <div class="main-title">HYDRAULIC CONDITION INTELLIGENCE</div>
        <div class="main-subtitle">
            Accumulator Condition Prediction System
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 10. OVERVIEW PAGE
# ============================================================

if page == "Overview":

    hero_style = get_hydraulic_hero_style()

    st.markdown(
        f"""
        <div class="hero" style="{hero_style}">
            <div class="status-line">● CONDITION MONITORING SYSTEM</div>
            <h1>Understanding the Health<br>
            of Hydraulic Accumulators</h1>
            <p>
                A data-driven monitoring project that analyses
                sensor measurements from a hydraulic system and
                investigates how machine operating conditions
                relate to accumulator condition.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    section_heading(
        "01 / SYSTEM SNAPSHOT",
        "Project at a glance",
        "A summary of the dataset and experimental setup."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Cycles", f"{TOTAL_CYCLES:,}")
    c2.metric("Selected Features", TOTAL_FEATURES)
    c3.metric("Training Cycles", f"{TRAINING_CYCLES:,}")
    c4.metric("Testing Cycles", f"{TEST_CYCLES:,}")

    interpretation(
        "The dataset contains 2,205 operating cycles. "
        "After removing constant and duplicate features, "
        "80 sensor-derived features were retained. "
        "The first 1,664 cycles were used for training and "
        "the later 541 cycles were reserved for chronological testing."
    )

    st.markdown("---")

    left, right = st.columns([1.15, 0.85], gap="large")

    with left:

        section_heading(
            "02 / DATA DISTRIBUTION",
            "Accumulator condition distribution",
            "Number of recorded cycles for each accumulator condition."
        )

        if sensor_valid:

            distribution = condition_distribution(sensor_df)

            fig = px.pie(
                distribution,
                names="Condition",
                values="Cycles",
                hole=0.62,
                color_discrete_sequence=[
                    "#39c6d6",
                    "#f0aa4b",
                    "#7d9eb0",
                    "#b46d5c"
                ]
            )

            fig.update_traces(
                textposition="inside",
                textinfo="percent+label",
                marker=dict(
                    line=dict(color="#111b23", width=3)
                )
            )

            fig.update_layout(
                showlegend=True,
                annotations=[
                    dict(
                        text="2,205<br>Cycles",
                        x=0.5,
                        y=0.5,
                        font_size=19,
                        showarrow=False,
                        font_color="#e7eef2"
                    )
                ]
            )

            st.plotly_chart(
                style_chart(fig, 350),
                use_container_width=True
            )

            interpretation(
                "This chart shows how the 2,205 recorded cycles are "
                "distributed across the four accumulator condition "
                "classes: 90, 100, 115 and 130. It helps us understand "
                "the representation of each class in the dataset. "
                "Condition 90 has the highest number of records, "
                "while conditions 100 and 115 have fewer records."
            )

            actual_series = pd.to_numeric(
                sensor_df["Accumulator_Condition"],
                errors="coerce"
            ).dropna().astype(int)

            actual_counts = (
                actual_series
                .value_counts()
                .reindex(CONDITION_CLASSES, fill_value=0)
                .to_dict()
            )

            unexpected_classes = sorted(
                set(actual_series.unique()) - set(CONDITION_CLASSES)
            )

            if unexpected_classes:

                warning_note(
                    f"Unexpected condition labels were found in "
                    f"Sensor_Data.csv: {unexpected_classes}. "
                    "The project uses only 90, 100, 115 and 130. "
                    "Please check the source data."
                )

            elif actual_counts != CONDITION_COUNTS:

                warning_note(
                    "The condition counts in Sensor_Data.csv do not "
                    "match the verified project totals. "
                    "The chart displays the values from the CSV file."
                )

        else:

            st.warning(
                "Sensor_Data.csv is missing or has an invalid structure."
            )

    with right:

        section_heading(
            "03 / DATASET PROFILE",
            "Sensor architecture",
            "Measurements collected from different parts of the hydraulic system."
        )

        sensor_info = [
            ("Pressure", "PS1 – PS6", "Hydraulic pressure measurements"),
            ("Temperature", "TS1 – TS4", "Temperature measurements"),
            ("Flow", "FS1 – FS2", "Fluid flow measurements"),
            ("Vibration", "VS1", "Vibration measurement"),
            ("Motor Power", "EPS1", "Motor power measurement")
        ]

        for name, codes, description in sensor_info:

            info_card(
                f"{name} · {codes}",
                description
            )

            st.write("")

        interpretation(
            "The dataset combines pressure, temperature, flow, "
            "vibration and motor power measurements. Together, "
            "these variables provide different perspectives on "
            "the operating behaviour of the hydraulic system."
        )

    st.markdown("---")

    section_heading(
        "04 / PROJECT WORKFLOW",
        "From sensor readings to condition prediction"
    )

    workflow = st.columns(4)

    workflow_items = [
        (
            "01",
            "Data Collection",
            "Use recorded sensor measurements from the hydraulic system."
        ),
        (
            "02",
            "Data Preparation",
            "Clean the dataset and prepare relevant sensor-derived features."
        ),
        (
            "03",
            "Model Development",
            "Train and compare machine learning classification models."
        ),
        (
            "04",
            "Evaluation",
            "Evaluate predictions using a chronological test dataset."
        )
    ]

    for col, item in zip(workflow, workflow_items):

        with col:

            info_card(
                f"{item[0]} / {item[1]}",
                item[2]
            )

    interpretation(
        "The workflow starts with understanding the sensor dataset, "
        "then preparing the features, training classification models "
        "and finally evaluating their performance. The final evaluation "
        "uses later cycles so that we can examine how well the model "
        "generalises to unseen future observations."
    )

    st.markdown("---")

    section_heading(
        "05 / KEY RESULT",
        "Model generalisation"
    )

    st.markdown(
        """
        The final Decision Tree model achieved **28.84% accuracy**
        and **22.34% macro F1** on the chronological test set.
        """
    )

    interpretation(
        "The final test result is lower than the training result. "
        "This indicates that the model learned patterns in the training "
        "data that did not transfer effectively to the later test cycles. "
        "This is an important limitation identified by the project."
    )


# ============================================================
# 11. SENSOR EXPLORER PAGE
# ============================================================

elif page == "Sensor Explorer":

    section_heading(
        "01 / SENSOR ANALYSIS",
        "Sensor Explorer",
        "Explore individual sensor-derived features and their behaviour across recorded cycles."
    )

    if not sensor_valid:

        st.error(
            "Sensor_Data.csv is missing or does not contain "
            "Cycle and Accumulator_Condition columns."
        )

    else:

        # Create the group -> sensor -> statistic mapping.
        feature_map = get_sensor_feature_map(sensor_df)

        if not feature_map:

            st.error(
                "No sensor features matching the expected naming format "
                "were found. Expected examples include PS1_mean, "
                "PS1_std, PS1_min and PS1_max."
            )

            st.write(
                "Available numeric columns:",
                get_sensor_columns(sensor_df)
            )

        else:

            # ------------------------------------------------
            # THREE-LEVEL SENSOR SELECTION
            # ------------------------------------------------

            filter1, filter2, filter3 = st.columns(3)

            available_groups = list(feature_map.keys())

            with filter1:

                selected_group = st.selectbox(
                    "Select sensor group",
                    available_groups
                )

            available_sensors = list(
                feature_map[selected_group].keys()
            )

            with filter2:

                selected_sensor_name = st.selectbox(
                    "Select sensor",
                    available_sensors
                )

            available_features = feature_map[
                selected_group
            ][selected_sensor_name]

            statistic_options = get_available_statistics(
                available_features
            )

            with filter3:

                selected_statistic = st.selectbox(
                    "Select statistic",
                    statistic_options
                )

            # Actual CSV column selected from the three dropdowns.
            selected_sensor = available_features[
                selected_statistic
            ]

            st.caption(
                f"Selected feature: {selected_sensor}"
            )

            st.markdown("---")

            # ------------------------------------------------
            # CONDITION FILTER
            # ------------------------------------------------

            conditions = CONDITION_CLASSES

            filter_condition_col, _ = st.columns(2)

            with filter_condition_col:

                selected_condition = st.selectbox(
                    "Filter by condition",
                    ["All"] + [str(x) for x in conditions]
                )

            filtered_df = sensor_df.copy()

            if selected_condition != "All":

                filtered_df = filtered_df[
                    pd.to_numeric(
                        filtered_df["Accumulator_Condition"],
                        errors="coerce"
                    ) == int(selected_condition)
                ]

            if filtered_df.empty:

                st.warning("No records match this filter.")

            else:

                min_cycle = int(filtered_df["Cycle"].min())
                max_cycle = int(filtered_df["Cycle"].max())

                cycle_range = st.slider(
                    "Select cycle range",
                    min_value=min_cycle,
                    max_value=max_cycle,
                    value=(min_cycle, max_cycle)
                )

                filtered_df = filtered_df[
                    filtered_df["Cycle"].between(
                        cycle_range[0],
                        cycle_range[1]
                    )
                ]

                values = pd.to_numeric(
                    filtered_df[selected_sensor],
                    errors="coerce"
                ).dropna()

                if values.empty:

                    st.warning(
                        "No numeric readings are available for this selection."
                    )

                else:

                    m1, m2, m3, m4 = st.columns(4)

                    m1.metric("Mean", f"{values.mean():.4f}")
                    m2.metric("Minimum", f"{values.min():.4f}")
                    m3.metric("Maximum", f"{values.max():.4f}")
                    m4.metric(
                        "Std. Deviation",
                        f"{values.std():.4f}"
                    )

                    interpretation(
                        f"These four values summarise the selected "
                        f"{selected_sensor} feature within the chosen "
                        f"cycle range. The mean represents its average "
                        f"value, minimum and maximum show its observed "
                        f"limits, and standard deviation describes how "
                        f"much the readings vary across the selected cycles."
                    )

                    st.markdown("---")

                    # ------------------------------------------------
                    # SENSOR TREND
                    # ------------------------------------------------

                    section_heading(
                        "02 / SENSOR TREND",
                        f"{selected_sensor} readings",
                        "Observe how the selected feature changes across cycles."
                    )

                    fig = px.line(
                        filtered_df.sort_values("Cycle"),
                        x="Cycle",
                        y=selected_sensor,
                        color="Accumulator_Condition",
                        color_discrete_sequence=[
                            "#39c6d6",
                            "#f0aa4b",
                            "#7d9eb0",
                            "#b46d5c"
                        ],
                        category_orders={
                            "Accumulator_Condition": CONDITION_CLASSES
                        },
                        labels={
                            "Cycle": "Cycle Number",
                            selected_sensor: "Sensor Reading",
                            "Accumulator_Condition": "Condition"
                        }
                    )

                    fig.update_traces(
                        line=dict(width=1.8)
                    )

                    st.plotly_chart(
                        style_chart(fig, 430),
                        use_container_width=True
                    )

                    interpretation(
                        f"This line chart displays the readings of "
                        f"{selected_sensor} across the selected cycle "
                        f"range. The horizontal axis represents cycle "
                        f"number and the vertical axis represents the "
                        f"recorded feature value. The different colours "
                        f"identify accumulator condition classes "
                        f"(90, 100, 115 and 130). Changes and fluctuations "
                        f"can help us explore whether the feature behaves "
                        f"differently across cycles or conditions. "
                        f"A visual pattern alone does not prove that "
                        f"the feature causes a particular accumulator condition."
                    )

                    st.markdown("---")

                    # ------------------------------------------------
                    # DESCRIPTIVE STATISTICS
                    # ------------------------------------------------

                    section_heading(
                        "03 / SENSOR STATISTICS",
                        "Descriptive statistics",
                        "Compare the selected feature across accumulator conditions."
                    )

                    stats = (
                        filtered_df.groupby("Accumulator_Condition")[
                            selected_sensor
                        ]
                        .agg(["count", "mean", "std", "min", "max"])
                        .reindex(CONDITION_CLASSES)
                        .reset_index()
                    )

                    stats.columns = [
                        "Condition",
                        "Count",
                        "Mean",
                        "Standard Deviation",
                        "Minimum",
                        "Maximum"
                    ]

                    st.dataframe(
                        stats.round(4),
                        use_container_width=True,
                        hide_index=True
                    )

                    interpretation(
                        "This table groups the selected feature by "
                        "accumulator condition. It includes all four "
                        "project classes: 90, 100, 115 and 130. Comparing "
                        "the mean and range across classes helps identify "
                        "possible differences in sensor behaviour. "
                        "Standard deviation indicates how consistent "
                        "or variable the readings are within each group. "
                        "These are descriptive comparisons, not proof of causation."
                    )

                    st.markdown("---")

                    # ------------------------------------------------
                    # FEATURE IMPORTANCE
                    # ------------------------------------------------

                    section_heading(
                        "04 / FEATURE IMPORTANCE",
                        "Most influential features",
                        "Feature importance values from the final Decision Tree model."
                    )

                    if importance_valid:

                        top_features = (
                            importance_df
                            .copy()
                            .sort_values(
                                "Importance",
                                ascending=False
                            )
                            .head(10)
                            .sort_values(
                                "Importance",
                                ascending=True
                            )
                        )

                        fig = px.bar(
                            top_features,
                            x="Importance",
                            y="Feature",
                            orientation="h",
                            color="Importance",
                            color_continuous_scale=[
                                "#21424e",
                                "#39c6d6",
                                "#f0aa4b"
                            ]
                        )

                        st.plotly_chart(
                            style_chart(fig, 400),
                            use_container_width=True
                        )

                        interpretation(
                            "This chart ranks the ten features with the "
                            "highest importance values in the final model. "
                            "A higher value means that the Decision Tree "
                            "relied more heavily on that feature when "
                            "making its splits. In our project, FS1_range "
                            "and PS1_mean were among the most influential "
                            "features. Importance does not mean that a "
                            "feature independently determines the "
                            "accumulator condition."
                        )

                    else:

                        st.warning(
                            "Feature_Importance.csv is missing or invalid."
                        )


# ============================================================
# 12. MODEL PERFORMANCE PAGE
# ============================================================

elif page == "Model Performance":

    section_heading(
        "01 / MODEL EVALUATION",
        "Model Performance",
        "Compare validation results and examine the final chronological test performance."
    )

    # --------------------------------------------------------
    # Validation Model Comparison
    # --------------------------------------------------------

    section_heading(
        "02 / VALIDATION RESULTS",
        "Validation Model Comparison",
        "Comparison of classification models using validation results."
    )

    if model_valid:

        comparison = model_df.copy()

        comparison["Accuracy (%)"] = (
            comparison["Accuracy"].apply(format_percentage)
        )

        comparison["Macro F1 (%)"] = (
            comparison["Macro F1"].apply(format_percentage)
        )

        comparison_long = comparison.melt(
            id_vars=["Model"],
            value_vars=["Accuracy (%)", "Macro F1 (%)"],
            var_name="Metric",
            value_name="Score"
        )

        fig = px.bar(
            comparison_long,
            x="Model",
            y="Score",
            color="Metric",
            barmode="group",
            color_discrete_sequence=[
                "#39c6d6",
                "#f0aa4b"
            ],
            text_auto=".1f"
        )

        fig.update_layout(
            yaxis_title="Score (%)",
            xaxis_title="Model"
        )

        st.plotly_chart(
            style_chart(fig, 420),
            use_container_width=True
        )

        interpretation(
            "This chart compares the validation accuracy and macro F1 "
            "scores of the models tested during model selection. "
            "Accuracy measures the overall proportion of correct "
            "predictions, while macro F1 considers the F1 score of "
            "each class equally before averaging. The Decision Tree "
            "achieved 50.14% validation accuracy in our recorded "
            "comparison. These are validation results, not the final "
            "chronological test results."
        )

        st.dataframe(
            comparison[
                ["Model", "Accuracy (%)", "Macro F1 (%)"]
            ].round(2),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.warning(
            "Model_Comparison.csv is missing or does not contain "
            "Model, Accuracy and Macro F1 columns."
        )

    st.markdown("---")

    # --------------------------------------------------------
    # Final Test Results
    # --------------------------------------------------------

    section_heading(
        "03 / FINAL EVALUATION",
        "Chronological Test Results",
        "Performance of the selected final Decision Tree model on later, unseen cycles."
    )

    metric_cols = st.columns(4)

    for col, (metric, value) in zip(
        metric_cols,
        FINAL_TEST_METRICS.items()
    ):

        col.metric(metric, f"{value:.2f}%")

    interpretation(
        "These metrics evaluate the final model on 541 later cycles, "
        "from cycle 1,665 to 2,205. Accuracy measures the overall "
        "percentage of correct predictions. Macro precision, recall "
        "and F1 calculate the corresponding metric for each class "
        "and give every class equal weight. The 28.84% accuracy is "
        "the final chronological test result, so it should not be "
        "confused with the 50.14% validation accuracy above."
    )

    warning_note(
        "Validation accuracy of 50.14% and chronological test accuracy "
        "of 28.84% refer to different evaluation stages. Both should "
        "be displayed with their correct labels."
    )

    st.markdown("---")

    # --------------------------------------------------------
    # Confusion Matrix
    # --------------------------------------------------------

    section_heading(
        "04 / CLASS-WISE EVALUATION",
        "Confusion Matrix and Classification Results",
        "Examine which accumulator conditions were correctly or incorrectly classified."
    )

    if prediction_valid:

        class_metrics, valid_predictions = calculate_class_metrics(
            prediction_df
        )

        if not valid_predictions.empty:

            unexpected_classes = get_unexpected_conditions(
                valid_predictions["Actual"],
                valid_predictions["Predicted"]
            )

            if unexpected_classes:

                warning_note(
                    f"Unexpected condition labels were found in "
                    f"Final_Predictions.csv: {unexpected_classes}. "
                    "The project uses only 90, 100, 115 and 130. "
                    "Please verify the prediction file before interpreting "
                    "the class-wise results."
                )

            # Keep the confusion matrix aligned with the four project classes.
            project_predictions = valid_predictions[
                valid_predictions["Actual"].isin(CONDITION_CLASSES)
                & valid_predictions["Predicted"].isin(CONDITION_CLASSES)
            ].copy()

            matrix = pd.crosstab(
                project_predictions["Actual"],
                project_predictions["Predicted"]
            )

            matrix = matrix.reindex(
                index=CONDITION_CLASSES,
                columns=CONDITION_CLASSES,
                fill_value=0
            )

            left, right = st.columns(
                [1.1, 0.9],
                gap="large"
            )

            with left:

                st.markdown("**Confusion Matrix**")

                fig = go.Figure(
                    data=go.Heatmap(
                        z=matrix.values,
                        x=[str(x) for x in CONDITION_CLASSES],
                        y=[str(x) for x in CONDITION_CLASSES],
                        colorscale=[
                            [0, "#14232c"],
                            [0.5, "#1e6874"],
                            [1, "#39c6d6"]
                        ],
                        text=matrix.values,
                        texttemplate="%{text}",
                        showscale=True
                    )
                )

                fig.update_layout(
                    xaxis_title="Predicted Condition",
                    yaxis_title="Actual Condition",
                    xaxis=dict(
                        categoryorder="array",
                        categoryarray=[
                            str(x) for x in CONDITION_CLASSES
                        ]
                    ),
                    yaxis=dict(
                        categoryorder="array",
                        categoryarray=[
                            str(x) for x in CONDITION_CLASSES
                        ]
                    )
                )

                st.plotly_chart(
                    style_chart(fig, 380),
                    use_container_width=True
                )

            with right:

                st.markdown("**Class-wise Metrics**")

                st.dataframe(
                    class_metrics.round(2),
                    use_container_width=True,
                    hide_index=True
                )

            interpretation(
                "In the confusion matrix, rows represent the actual "
                "conditions and columns represent the conditions "
                "predicted by the model. Values along the diagonal "
                "represent correct classifications. Values outside "
                "the diagonal represent incorrect classifications. "
                "The class-wise table provides precision, recall and "
                "F1 for each of the four project conditions: 90, 100, "
                "115 and 130. It helps us identify which classes the "
                "model recognises well and which classes it struggles "
                "to identify."
            )

            prediction_accuracy = (
                valid_predictions["Actual"]
                == valid_predictions["Predicted"]
            ).mean() * 100

            st.metric(
                "Accuracy calculated from prediction records",
                f"{prediction_accuracy:.2f}%"
            )

            st.caption(
                "This accuracy is calculated directly from "
                "Final_Predictions.csv. Confirm that the file contains "
                "the 541 chronological test predictions before treating "
                "it as the final test accuracy."
            )

        else:

            st.warning("No valid prediction records were found.")

    else:

        st.warning(
            "Final_Predictions.csv is missing or does not contain "
            "Actual_Condition and Predicted_Condition columns."
        )

    st.markdown("---")

    # --------------------------------------------------------
    # Training vs Testing Interpretation
    # --------------------------------------------------------

    section_heading(
        "05 / GENERALISATION ANALYSIS",
        "Training and testing performance"
    )

    train_test_gap = (
        TRAINING_ACCURACY - FINAL_TEST_METRICS["Accuracy"]
    )

    g1, g2, g3 = st.columns(3)

    g1.metric(
        "Training Accuracy",
        f"{TRAINING_ACCURACY:.2f}%"
    )

    g2.metric(
        "Test Accuracy",
        f"{FINAL_TEST_METRICS['Accuracy']:.2f}%"
    )

    g3.metric(
        "Accuracy Gap",
        f"{train_test_gap:.2f} pp"
    )

    interpretation(
        "The training accuracy is 81.43%, while the chronological "
        "test accuracy is 28.84%. This creates a gap of 52.59 "
        "percentage points. The large difference suggests that "
        "the model does not generalise well to later cycles. "
        "Possible sequence or distribution shifts may contribute "
        "to this difference and require further investigation."
    )


# ============================================================
# 13. PREDICTIONS PAGE
# ============================================================

elif page == "Predictions":

    section_heading(
        "01 / PREDICTION ANALYSIS",
        "Prediction Records",
        "Inspect the actual accumulator conditions alongside the model's predicted conditions."
    )

    if not prediction_valid:

        st.error(
            "Final_Predictions.csv is missing or has an invalid structure."
        )

    else:

        records = prediction_df.copy()

        records["Actual_Condition"] = pd.to_numeric(
            records["Actual_Condition"],
            errors="coerce"
        )

        records["Predicted_Condition"] = pd.to_numeric(
            records["Predicted_Condition"],
            errors="coerce"
        )

        records = records.dropna(
            subset=[
                "Actual_Condition",
                "Predicted_Condition"
            ]
        ).copy()

        records["Actual_Condition"] = (
            records["Actual_Condition"].astype(int)
        )

        records["Predicted_Condition"] = (
            records["Predicted_Condition"].astype(int)
        )

        records["Result"] = np.where(
            records["Actual_Condition"]
            == records["Predicted_Condition"],
            "Correct",
            "Incorrect"
        )

        if records.empty:

            st.warning("No valid prediction records are available.")

        else:

            # Identify labels outside the project's four classes.
            unexpected_classes = get_unexpected_conditions(
                records["Actual_Condition"],
                records["Predicted_Condition"]
            )

            if unexpected_classes:

                warning_note(
                    f"Unexpected condition labels were found in "
                    f"Final_Predictions.csv: {unexpected_classes}. "
                    "Expected project classes are 90, 100, 115 and 130. "
                    "Please check the source prediction file."
                )

            accuracy = (
                records["Result"] == "Correct"
            ).mean() * 100

            correct = (
                records["Result"] == "Correct"
            ).sum()

            incorrect = (
                records["Result"] == "Incorrect"
            ).sum()

            a, b, c, d = st.columns(4)

            a.metric("Prediction Records", f"{len(records):,}")
            b.metric("Correct Predictions", f"{correct:,}")
            c.metric("Incorrect Predictions", f"{incorrect:,}")
            d.metric("Record Accuracy", f"{accuracy:.2f}%")

            interpretation(
                "This summary counts how many records in the prediction "
                "file were classified correctly and incorrectly. "
                "Record accuracy is calculated by dividing the number "
                "of correct predictions by the total number of valid "
                "prediction records. It should be interpreted as "
                "chronological test accuracy only if this file contains "
                "the final chronological test predictions."
            )

            st.markdown("---")

            section_heading(
                "02 / ACTUAL VS PREDICTED",
                "Condition Comparison",
                "Compare the number of actual and predicted records for each condition."
            )

            # ------------------------------------------------
            # ACTUAL VS PREDICTED CONDITION COMPARISON
            # VERTICAL GROUPED BAR CHART
            # ------------------------------------------------

            # Keep all four verified project classes in the correct order.
            condition_labels = [
                str(condition) for condition in CONDITION_CLASSES
            ]

            # Calculate actual record counts from the prediction CSV.
            actual_counts = (
                records["Actual_Condition"]
                .value_counts()
                .reindex(CONDITION_CLASSES, fill_value=0)
                .astype(int)
            )

            # Calculate predicted record counts from the prediction CSV.
            predicted_counts = (
                records["Predicted_Condition"]
                .value_counts()
                .reindex(CONDITION_CLASSES, fill_value=0)
                .astype(int)
            )

            comparison_df = pd.DataFrame({
                "Condition": condition_labels,
                "Actual": actual_counts.values,
                "Predicted": predicted_counts.values
            })

            # Calculate the vertical axis limit using real data.
            max_count = max(
                int(comparison_df["Actual"].max()),
                int(comparison_df["Predicted"].max()),
                1
            )

            # Create vertical grouped bars.
            # Values are intentionally not printed on top of the bars.
            # Exact values are displayed in a separate table below.
            fig = go.Figure()

            fig.add_trace(
                go.Bar(
                    x=comparison_df["Condition"],
                    y=comparison_df["Actual"],
                    name="Actual",
                    marker_color="#39c6d6",
                    hovertemplate=(
                        "Condition: %{x}<br>"
                        "Actual records: %{y:,}"
                        "<extra></extra>"
                    )
                )
            )

            fig.add_trace(
                go.Bar(
                    x=comparison_df["Condition"],
                    y=comparison_df["Predicted"],
                    name="Predicted",
                    marker_color="#f0aa4b",
                    hovertemplate=(
                        "Condition: %{x}<br>"
                        "Predicted records: %{y:,}"
                        "<extra></extra>"
                    )
                )
            )

            # Apply the existing dashboard chart styling.
            fig = style_chart(fig, 440)

            # Set graph-specific layout.
            fig.update_layout(
                barmode="group",
                bargap=0.30,
                bargroupgap=0.12,

                xaxis=dict(
                    title="Accumulator Condition",
                    type="category",
                    categoryorder="array",
                    categoryarray=condition_labels,
                    tickmode="array",
                    tickvals=condition_labels,
                    ticktext=condition_labels,
                    tickfont=dict(
                        size=14,
                        color="#e7eef2"
                    ),
                    showgrid=False,
                    automargin=True
                ),

                yaxis=dict(
                    title="Number of Records",
                    range=[0, max_count * 1.18],
                    dtick=max(
                        1,
                        int(np.ceil(max_count / 5))
                    ),
                    tickformat="d",
                    tickfont=dict(
                        size=12,
                        color="#b7c5cc"
                    ),
                    gridcolor="#263640",
                    zeroline=True,
                    zerolinecolor="#52636d",
                    automargin=True
                ),

                legend=dict(
                    title="Record Type",
                    orientation="h",
                    y=1.12,
                    x=0.5,
                    xanchor="center",
                    yanchor="bottom",
                    font=dict(
                        size=12,
                        color="#e7eef2"
                    )
                ),

                margin=dict(
                    l=65,
                    r=35,
                    t=65,
                    b=65
                )
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
                config={
                    "displayModeBar": False,
                    "responsive": True
                }
            )

            # Display exact counts separately so that they never
            # overlap the bars, axis labels or legend.
            st.caption("EXACT COUNTS BY CONDITION")

            st.dataframe(
                comparison_df.rename(columns={
                    "Condition": "Accumulator Condition",
                    "Actual": "Actual Records",
                    "Predicted": "Predicted Records"
                }),
                use_container_width=True,
                hide_index=True
            )

            interpretation(
                "The vertical grouped bar chart compares the actual "
                "distribution with the model's predicted distribution "
                "for all four project conditions: 90, 100, 115 and 130. "
                "The cyan bars represent actual records and the amber "
                "bars represent predicted records. The exact values "
                "are displayed in the table below the chart to prevent "
                "labels from overlapping. Hover over a bar to see its "
                "individual count."
            )

            st.markdown("---")

            section_heading(
                "03 / RECORD FILTERS",
                "Explore individual predictions"
            )

            f1, f2 = st.columns(2)

            with f1:

                result_filter = st.selectbox(
                    "Prediction result",
                    ["All", "Correct", "Incorrect"]
                )

            with f2:

                actual_filter = st.selectbox(
                    "Actual condition",
                    ["All"] + [
                        str(condition)
                        for condition in CONDITION_CLASSES
                    ]
                )

            filtered_records = records.copy()

            if result_filter != "All":

                filtered_records = filtered_records[
                    filtered_records["Result"] == result_filter
                ]

            if actual_filter != "All":

                filtered_records = filtered_records[
                    filtered_records["Actual_Condition"]
                    == int(actual_filter)
                ]

            display_columns = [
                "Actual_Condition",
                "Predicted_Condition",
                "Result"
            ]

            st.dataframe(
                filtered_records[display_columns].reset_index(drop=True),
                use_container_width=True,
                hide_index=True
            )

            interpretation(
                "Each row represents one prediction record. "
                "The actual condition is the recorded target value, "
                "while the predicted condition is the model output. "
                "A row marked Correct means both values match. "
                "A row marked Incorrect means the model predicted "
                "a different condition."
            )

            csv_data = filtered_records[
                display_columns
            ].to_csv(index=False).encode("utf-8")

            st.download_button(
                label="Download filtered prediction records",
                data=csv_data,
                file_name="hydraulic_prediction_records.csv",
                mime="text/csv"
            )

            st.caption(
                "The displayed row number is only the position in "
                "the prediction file. A cycle number is not assigned "
                "because the prediction CSV does not necessarily contain cycle IDs."
            )


# ============================================================
# 14. PROJECT DETAILS PAGE
# ============================================================

elif page == "Project Details":

    section_heading(
        "01 / PROJECT DOCUMENTATION",
        "About the Project",
        "Dataset, sensor architecture, methodology and limitations."
    )

    hero_style = get_hydraulic_hero_style()

    st.markdown(
        f"""
        <div class="hero" style="{hero_style}">
            <div class="status-line">PROJECT OVERVIEW</div>
            <h1>Hydraulic Accumulator<br>Condition Prediction</h1>
            <p>
                This project investigates the use of sensor-derived
                measurements and machine learning classification
                techniques to predict the condition of a hydraulic
                accumulator.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    section_heading(
        "02 / DATASET",
        "UCI Hydraulic System Dataset"
    )

    st.write(
        "The project uses the Condition Monitoring of Hydraulic "
        "Systems dataset. The recorded data represents repeated "
        "operating cycles of a hydraulic test rig."
    )

    dataset_cols = st.columns(3)

    dataset_cols[0].metric("Recorded Cycles", "2,205")
    dataset_cols[1].metric("Original Features", "84")
    dataset_cols[2].metric("Selected Features", "80")

    interpretation(
        "The original prepared dataset contained 84 sensor-derived "
        "features. After removing constant and duplicate features, "
        "80 features were retained for model development."
    )

    st.markdown("---")

    section_heading(
        "03 / SENSOR ARCHITECTURE",
        "Sensors used in the system"
    )

    sensor_details = [
        (
            "Pressure Sensors",
            "PS1 – PS6",
            "Measure hydraulic pressure at different points in the system."
        ),
        (
            "Temperature Sensors",
            "TS1 – TS4",
            "Capture temperature behaviour during system operation."
        ),
        (
            "Flow Sensors",
            "FS1 – FS2",
            "Measure fluid flow within the hydraulic circuit."
        ),
        (
            "Vibration Sensor",
            "VS1",
            "Records vibration-related behaviour."
        ),
        (
            "Motor Power Sensor",
            "EPS1",
            "Captures motor power measurements."
        )
    ]

    for name, codes, description in sensor_details:

        info_card(
            f"{name} / {codes}",
            description
        )

        st.write("")

    st.markdown("---")

    section_heading(
        "04 / METHODOLOGY",
        "Project development pipeline"
    )

    methodology = [
        (
            "Data Understanding",
            "Study the hydraulic dataset, sensor variables and target condition."
        ),
        (
            "Data Preparation",
            "Clean the dataset and remove constant or duplicate features."
        ),
        (
            "Feature Preparation",
            "Use 80 selected sensor-derived features for model development."
        ),
        (
            "Chronological Splitting",
            "Use the first 1,664 cycles for training and the later 541 cycles for testing."
        ),
        (
            "Model Comparison",
            "Compare baseline and classification models using validation results."
        ),
        (
            "Final Evaluation",
            "Evaluate the selected Decision Tree model on the chronological test set."
        )
    ]

    for i, (title, description) in enumerate(methodology, start=1):

        info_card(
            f"{i:02d} / {title}",
            description
        )

        st.write("")

    interpretation(
        "The chronological split preserves the order of the operating "
        "cycles. Earlier cycles are used for training, while later "
        "cycles are kept for testing. This helps examine how the "
        "trained model performs on observations that occur later "
        "in the recorded sequence."
    )

    st.markdown("---")

    section_heading(
        "05 / TARGET VARIABLE",
        "Accumulator condition classes"
    )

    st.write(
        "The target variable is Accumulator_Condition. "
        "The four recorded condition classes are 90, 100, 115 and 130."
    )

    condition_df = pd.DataFrame({
        "Condition": list(CONDITION_CLASSES),
        "Number of Cycles": [
            CONDITION_COUNTS[condition]
            for condition in CONDITION_CLASSES
        ]
    })

    st.dataframe(
        condition_df,
        use_container_width=True,
        hide_index=True
    )

    interpretation(
        "These four values represent the condition classes that "
        "the classification model attempts to predict. The model "
        "learns relationships between the sensor-derived features "
        "and the target condition using the training data."
    )

    st.markdown("---")

    section_heading(
        "06 / LIMITATIONS",
        "Understanding the model's limitations"
    )

    limitations = [
        "The final chronological test accuracy is considerably lower than the training accuracy.",
        "The chronological test set contains later cycles that may have different patterns from earlier cycles.",
        "Feature importance indicates model reliance, not a causal relationship between a sensor and accumulator condition.",
        "The model should not be treated as a deployment-ready industrial monitoring solution.",
        "Further investigation, additional validation and improved generalisation are needed."
    ]

    for item in limitations:

        st.markdown(f"- {item}")

    interpretation(
        "The main limitation is the difference between training and "
        "test performance. The current model does not generalise "
        "strongly to later cycles. Further work should investigate "
        "possible distribution shifts, model robustness and "
        "alternative validation strategies."
    )

    st.markdown("---")

    section_heading(
        "07 / CONCLUSION",
        "Project outcome"
    )

    st.write(
        "The project demonstrates a complete workflow for exploring "
        "hydraulic sensor data, preparing features, comparing machine "
        "learning models and evaluating accumulator condition predictions. "
        "The chronological test results also highlight the importance "
        "of testing models on later observations and reporting limitations "
        "transparently."
    )


# ============================================================
# 15. DATA FILE STATUS
# ============================================================

with st.expander("DATA FILE STATUS / CHECK"):

    status_data = pd.DataFrame({
        "File": [
            "Sensor_Data.csv",
            "Model_Comparison.csv",
            "Final_Predictions.csv",
            "Feature_Importance.csv"
        ],
        "Status": [
            "Loaded" if sensor_valid else "Missing / Invalid",
            "Loaded" if model_valid else "Missing / Invalid",
            "Loaded" if prediction_valid else "Missing / Invalid",
            "Loaded" if importance_valid else "Missing / Invalid"
        ]
    })

    st.dataframe(
        status_data,
        use_container_width=True,
        hide_index=True
    )

    if sensor_valid:

        st.write(
            f"Sensor dataset: {sensor_df.shape[0]} rows × "
            f"{sensor_df.shape[1]} columns"
        )

    if model_valid:

        st.write(
            f"Model comparison: {model_df.shape}"
        )

    if prediction_valid:

        st.write(
            f"Prediction records: {len(prediction_df)}"
        )

    if importance_valid:

        st.write(
            f"Feature importance records: {len(importance_df)}"
        )


# ============================================================
# 16. FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">
        HYDRAULIC CONDITION INTELLIGENCE
        &nbsp; | &nbsp;
        SENSOR ANALYTICS
        &nbsp; | &nbsp;
        MACHINE LEARNING
        <br><br>
        ACADEMIC PROJECT / CONDITION MONITORING OF HYDRAULIC SYSTEMS
    </div>
    """,
    unsafe_allow_html=True
)
