import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from datetime import time

st.set_page_config(page_title="Depression Severity & Symptom Predictor", page_icon="🧠", layout="wide")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

EXTERNAL_PREDICTORS = [
    "RIDAGEYR", "INDFMPIR", "SLD012", "SLD013", "SLQ300_min", "SLQ310_min", "PAD680",
    "RIAGENDR", "RIDRETH3", "DMDEDUC2", "DMDMARTZ", "SLQ030", "SLQ040", "SLQ120", "OCD150", "PAQ605"
]

STAGE1_PROB_COLS = [
    "P_minimal", "P_mild", "P_moderate", "P_mod_severe", "P_severe"
]

FEATURE_LABELS = {
    "RIDAGEYR": "Age in years",
    "INDFMPIR": "Family income-to-poverty ratio",
    "SLD012": "Average sleep hours per weekday/workday",
    "SLD013": "Average sleep hours per weekend/non-workday",
    "SLQ300_min": "Usual sleep time on weekdays/workdays (minutes since midnight)",
    "SLQ310_min": "Usual wake time on weekdays/workdays (minutes since midnight)",
    "PAD680": "Sedentary time (minutes/day)",
    "RIAGENDR": "Gender",
    "RIDRETH3": "Race/ethnicity",
    "DMDEDUC2": "Education level",
    "DMDMARTZ": "Marital status",
    "SLQ030": "Snoring frequency",
    "SLQ040": "Breathing stops / gasping during sleep frequency",
    "SLQ120": "Daytime sleepiness frequency",
    "OCD150": "Employment status / work type",
    "PAQ605": "Vigorous recreational activity",
    "P_minimal": "Stage 1 probability: Minimal severity",
    "P_mild": "Stage 1 probability: Mild severity",
    "P_moderate": "Stage 1 probability: Moderate severity",
    "P_mod_severe": "Stage 1 probability: Moderately severe",
    "P_severe": "Stage 1 probability: Severe"
}

SEVERITY_LABELS = {
    0: "Minimal",
    1: "Mild",
    2: "Moderate",
    3: "Moderately severe",
    4: "Severe",
}

EXPLAINABILITY_SUMMARIES = {
    "stage1": {
        "title": "What the Stage 1 model looked at most",
        "summary": (
            "The severity model relied most on sleep-related problems, daily inactivity, age, "
            "education, work status, and general life context. In simple terms, the model paid "
            "most attention to poor-quality sleep signals together with demographic and lifestyle factors "
            "when estimating overall depression severity."
        ),
        "bullet_points": [
            "Sleep-related problems were among the strongest signals.",
            "Lower daily activity and broader life context also mattered.",
            "Age, education, work status, and marital status contributed meaningful context.",
        ],
    },
    "sleep": {
        "title": "How the sleep-disturbance model should be read",
        "summary": (
            "For sleep disturbance, the model focused mainly on other sleep-related warning signs, "
            "such as daytime sleepiness, breathing/snoring-related problems, sleep timing, and some demographic context. "
            "This means the prediction was influenced more by sleep quality and sleep routine than by sleep hours alone."
        ),
        "bullet_points": [
            "The model looked strongly at daytime sleepiness and breathing/snoring-related sleep issues.",
            "Usual sleep time also mattered, suggesting sleep routine was important.",
            "Age, gender, race/ethnicity, and marital status added supporting context.",
        ],
    },
    "energy": {
        "title": "How the low-energy model should be read",
        "summary": (
            "For low energy, the model relied most on daytime sleepiness, age, gender, economic situation, "
            "sleep timing, and education. In simple terms, fatigue-related symptoms were linked not only to sleep-related "
            "difficulty, but also to broader demographic and socioeconomic context."
        ),
        "bullet_points": [
            "Daytime sleepiness was the strongest signal.",
            "Age and gender mattered.",
            "Income and education added useful context for the prediction.",
        ],
    },
    "appetite": {
        "title": "How the appetite-disturbance model should be read",
        "summary": (
            "For appetite disturbance, the model paid most attention to daytime sleepiness, age, gender, education, and race/ethnicity. "
            "This was also the one symptom where Stage 1 severity probabilities added a small amount of extra value, which suggests that "
            "the person's broader depression-severity pattern helped slightly when predicting appetite-related symptoms."
        ),
        "bullet_points": [
            "Sleep-related difficulty still played an important role.",
            "Age, gender, education, and race/ethnicity were also influential.",
            "Stage 1 severity probabilities added a small extra signal here.",
        ],
    },
    "concentration": {
        "title": "How the concentration-difficulty model should be read",
        "summary": (
            "For concentration difficulty, the model focused mostly on daytime sleepiness, work status, age, wake-up time, marital status, "
            "education, and other sleep-related issues. In simple terms, concentration problems were predicted mainly from sleep quality, "
            "sleep routine, and daily life context."
        ),
        "bullet_points": [
            "Daytime sleepiness was the strongest signal.",
            "Work status and age were also important.",
            "Wake-up time and other sleep-related problems added useful information.",
        ],
    },
}

GENDER_OPTIONS = {
    "Male": 1.0,
    "Female": 2.0,
}

RIDRETH3_OPTIONS = {
    "Mexican American": 1.0,
    "Other Hispanic": 2.0,
    "Non-Hispanic White": 3.0,
    "Non-Hispanic Black": 4.0,
    "Non-Hispanic Asian": 6.0,
    "Other Race / Multi-Racial": 7.0,
}

DMDEDUC2_OPTIONS = {
    "Less than 9th grade": 1.0,
    "9–11th grade": 2.0,
    "High school / GED": 3.0,
    "Some college / AA degree": 4.0,
    "College graduate or above": 5.0,
}

DMDMARTZ_OPTIONS = {
    "Married or living with partner": 1.0,
    "Widowed / divorced / separated": 2.0,
    "Never married": 3.0,
}

SLQ030_OPTIONS = {
    "Never": 0.0,
    "Rarely": 1.0,
    "Occasionally": 2.0,
    "Frequently": 3.0,
}

SLQ040_OPTIONS = {
    "Never": 0.0,
    "Rarely": 1.0,
    "Occasionally": 2.0,
    "Frequently": 3.0,
}

SLQ120_OPTIONS = {
    "Never": 0.0,
    "Rarely": 1.0,
    "Sometimes": 2.0,
    "Often": 3.0,
}

OCD150_OPTIONS = {
    "Working at a job or business": 1.0,
    "Has a job or business but was not at work": 2.0,
    "Looking for work": 3.0,
    "Not working at a job or business": 4.0,
}

PAQ605_OPTIONS = {
    "Yes": 1.0,
    "No": 2.0,
}

GENDER_LABELS = {v: k for k, v in GENDER_OPTIONS.items()}
RIDRETH3_LABELS = {v: k for k, v in RIDRETH3_OPTIONS.items()}
DMDEDUC2_LABELS = {v: k for k, v in DMDEDUC2_OPTIONS.items()}
DMDMARTZ_LABELS = {v: k for k, v in DMDMARTZ_OPTIONS.items()}
SLQ030_LABELS = {v: k for k, v in SLQ030_OPTIONS.items()}
SLQ040_LABELS = {v: k for k, v in SLQ040_OPTIONS.items()}
SLQ120_LABELS = {v: k for k, v in SLQ120_OPTIONS.items()}
OCD150_LABELS = {v: k for k, v in OCD150_OPTIONS.items()}
PAQ605_LABELS = {v: k for k, v in PAQ605_OPTIONS.items()}


@st.cache_resource
def load_models_and_outputs():
    assets = {
        "stage1_model": joblib.load(MODELS_DIR / "stage1_best_model.pkl"),
        "stage2_sleep_model": joblib.load(MODELS_DIR / "stage2_sleep_best_model.pkl"),
        "stage2_energy_model": joblib.load(MODELS_DIR / "stage2_energy_best_model.pkl"),
        "stage2_appetite_model": joblib.load(MODELS_DIR / "stage2_appetite_best_model.pkl"),
        "stage2_concentration_model": joblib.load(MODELS_DIR / "stage2_concentration_best_model.pkl"),
        "registry": pd.read_csv(OUTPUTS_DIR / "model_registry.csv"),
        "stage1_importance": pd.read_csv(OUTPUTS_DIR / "stage1_permutation_importance.csv"),
        "stage2_sleep_importance": pd.read_csv(OUTPUTS_DIR / "stage2_sleep_permutation_importance.csv"),
        "stage2_energy_importance": pd.read_csv(OUTPUTS_DIR / "stage2_energy_permutation_importance.csv"),
        "stage2_appetite_importance": pd.read_csv(OUTPUTS_DIR / "stage2_appetite_permutation_importance.csv"),
        "stage2_concentration_importance": pd.read_csv(OUTPUTS_DIR / "stage2_concentration_permutation_importance.csv"),
    }
    return assets


def minutes_from_time(t: time) -> float:
    return float(t.hour * 60 + t.minute)


def minutes_to_clock_str(minutes: float) -> str:
    total = int(minutes) % 1440
    hh = total // 60
    mm = total % 60
    return f"{hh:02d}:{mm:02d}"


def income_ratio_text(value: float) -> str:
    if value < 1:
        return "below the poverty line"
    if value < 2:
        return "around 1 to 2 times the poverty threshold"
    if value < 4:
        return "around 2 to 4 times the poverty threshold"
    return "well above the poverty threshold"


def describe_case_feature(feature: str, external_df: pd.DataFrame, stage1_prob_df: pd.DataFrame) -> str:
    if feature in external_df.columns:
        value = external_df.iloc[0][feature]
    else:
        value = stage1_prob_df.iloc[0][feature]

    if feature == "RIDAGEYR":
        return f"Age was entered as {int(value)} years."
    if feature == "INDFMPIR":
        return f"Family income-to-poverty ratio was entered as {value:.2f}, which suggests a household status {income_ratio_text(float(value))}."
    if feature == "SLD012":
        return f"Average sleep on a typical weekday/workday was entered as {value:.1f} hours."
    if feature == "SLD013":
        return f"Average sleep on a typical weekend/non-workday was entered as {value:.1f} hours."
    if feature == "SLQ300_min":
        return f"Usual sleep time on weekdays/workdays was entered as {minutes_to_clock_str(float(value))}."
    if feature == "SLQ310_min":
        return f"Usual wake time on weekdays/workdays was entered as {minutes_to_clock_str(float(value))}."
    if feature == "PAD680":
        return f"Sedentary time was entered as {int(value)} minutes per day spent sitting or inactive while awake."
    if feature == "RIAGENDR":
        return f"Gender was entered as {GENDER_LABELS.get(float(value), value)}."
    if feature == "RIDRETH3":
        return f"Race/ethnicity was entered as {RIDRETH3_LABELS.get(float(value), value)}."
    if feature == "DMDEDUC2":
        return f"Education level was entered as {DMDEDUC2_LABELS.get(float(value), value)}."
    if feature == "DMDMARTZ":
        return f"Marital status was entered as {DMDMARTZ_LABELS.get(float(value), value)}."
    if feature == "SLQ030":
        return f"Snoring frequency was entered as {SLQ030_LABELS.get(float(value), value)}."
    if feature == "SLQ040":
        return f"Breathing stops / gasping during sleep was entered as {SLQ040_LABELS.get(float(value), value)}."
    if feature == "SLQ120":
        return f"Daytime sleepiness frequency was entered as {SLQ120_LABELS.get(float(value), value)}."
    if feature == "OCD150":
        return f"Employment status was entered as {OCD150_LABELS.get(float(value), value)}."
    if feature == "PAQ605":
        return f"Vigorous recreational activity was entered as {PAQ605_LABELS.get(float(value), value)}."
    if feature == "P_minimal":
        return f"The Stage 1 model assigned a {value:.3f} probability to Minimal severity."
    if feature == "P_mild":
        return f"The Stage 1 model assigned a {value:.3f} probability to Mild severity."
    if feature == "P_moderate":
        return f"The Stage 1 model assigned a {value:.3f} probability to Moderate severity."
    if feature == "P_mod_severe":
        return f"The Stage 1 model assigned a {value:.3f} probability to Moderately severe depression."
    if feature == "P_severe":
        return f"The Stage 1 model assigned a {value:.3f} probability to Severe depression."

    return f"{FEATURE_LABELS.get(feature, feature)} was entered as {value}."


def case_contributor_lines(importance_df: pd.DataFrame, external_df: pd.DataFrame, stage1_prob_df: pd.DataFrame, top_n: int = 5):
    temp = importance_df.copy()
    temp = temp[temp["importance_mean"] > 0].head(top_n)
    return [describe_case_feature(feature, external_df, stage1_prob_df) for feature in temp["feature"].tolist()]


def top_features_table(df: pd.DataFrame, n: int = 8) -> pd.DataFrame:
    temp = df.copy().head(n)
    temp["feature_label"] = temp["feature"].map(FEATURE_LABELS).fillna(temp["feature"])
    return temp[["feature_label", "importance_mean", "importance_std"]]


def render_explainability_section(section_key: str, importance_df: pd.DataFrame, n: int = 8):
    content = EXPLAINABILITY_SUMMARIES[section_key]
    st.markdown(f"**{content['title']}**")
    st.write(content["summary"])
    for bullet in content["bullet_points"]:
        st.markdown(f"- {bullet}")

    st.caption(
        "These points describe what the model relied on most for prediction. They show predictive importance, not definite causes."
    )

    with st.expander("See top model features"):
        st.dataframe(top_features_table(importance_df, n=n), use_container_width=True, hide_index=True)


def build_external_input() -> pd.DataFrame:
    st.sidebar.header("Input Variables")

    age = st.sidebar.slider("Age in years", min_value=18, max_value=80, value=35)
    gender = st.sidebar.selectbox("Gender", list(GENDER_OPTIONS.keys()))
    race = st.sidebar.selectbox("Race/ethnicity", list(RIDRETH3_OPTIONS.keys()))
    education = st.sidebar.selectbox("Education level", list(DMDEDUC2_OPTIONS.keys()))
    marital = st.sidebar.selectbox("Marital status", list(DMDMARTZ_OPTIONS.keys()))

    income_ratio = st.sidebar.number_input("Family income-to-poverty ratio", min_value=0.0, max_value=5.0, value=2.0, step=0.01)

    weekday_sleep = st.sidebar.number_input(
        "Average sleep hours per weekday/workday (enter hours for one typical weekday/workday, not the total for all weekdays/workdays)",
        min_value=2.0,
        max_value=14.0,
        value=7.5,
        step=0.5,
    )
    weekend_sleep = st.sidebar.number_input(
        "Average sleep hours per weekend/non-workday (enter hours for one typical weekend/non-workday, not the total for all weekend days)",
        min_value=2.0,
        max_value=14.0,
        value=8.0,
        step=0.5,
    )

    sleep_time = st.sidebar.time_input("Usual clock time you fall asleep on weekdays/workdays", value=time(22, 0))
    wake_time = st.sidebar.time_input("Usual clock time you wake up on weekdays/workdays", value=time(6, 30))

    sedentary = st.sidebar.number_input("Sedentary time (minutes per day spent sitting/inactive while awake)", min_value=0.0, max_value=1320.0, value=300.0, step=10.0)

    slq030 = st.sidebar.selectbox("How often do you snore?", list(SLQ030_OPTIONS.keys()))
    slq040 = st.sidebar.selectbox("How often do you stop breathing / gasp during sleep?", list(SLQ040_OPTIONS.keys()))
    slq120 = st.sidebar.selectbox("How often do you feel sleepy during the day?", list(SLQ120_OPTIONS.keys()))
    ocd150 = st.sidebar.selectbox("Current employment status", list(OCD150_OPTIONS.keys()))
    paq605 = st.sidebar.selectbox("Do you do vigorous recreational activity (intense exercise/sports in free time)?", list(PAQ605_OPTIONS.keys()))

    row = {
        "RIDAGEYR": float(age),
        "INDFMPIR": float(income_ratio),
        "SLD012": float(weekday_sleep),
        "SLD013": float(weekend_sleep),
        "SLQ300_min": minutes_from_time(sleep_time),
        "SLQ310_min": minutes_from_time(wake_time),
        "PAD680": float(sedentary),
        "RIAGENDR": GENDER_OPTIONS[gender],
        "RIDRETH3": RIDRETH3_OPTIONS[race],
        "DMDEDUC2": DMDEDUC2_OPTIONS[education],
        "DMDMARTZ": DMDMARTZ_OPTIONS[marital],
        "SLQ030": SLQ030_OPTIONS[slq030],
        "SLQ040": SLQ040_OPTIONS[slq040],
        "SLQ120": SLQ120_OPTIONS[slq120],
        "OCD150": OCD150_OPTIONS[ocd150],
        "PAQ605": PAQ605_OPTIONS[paq605],
    }

    return pd.DataFrame([row])


def predict_stage2(model, registry_row, external_df, stage1_prob_df):
    uses_stage1 = bool(registry_row["uses_stage1_probabilities"])
    if uses_stage1:
        X = pd.concat([external_df.reset_index(drop=True), stage1_prob_df.reset_index(drop=True)], axis=1)
    else:
        X = external_df.copy()

    pred = int(model.predict(X)[0])
    proba = float(model.predict_proba(X)[0, 1])
    return pred, proba


assets = load_models_and_outputs()
registry = assets["registry"]

st.title("Depression Severity & Symptom Prediction App")
st.caption("Uses the final Stage 1 and Stage 2 thesis models to generate severity and symptom predictions from user-entered predictors.")

external_df = build_external_input()

col1, col2 = st.columns([1.1, 0.9])

with col1:
    st.subheader("Entered Predictor Profile")
    preview_df = external_df.copy().T.reset_index()
    preview_df.columns = ["feature", "value"]
    preview_df["label"] = preview_df["feature"].map(FEATURE_LABELS).fillna(preview_df["feature"])
    st.dataframe(preview_df[["label", "value"]], use_container_width=True, hide_index=True)

run_clicked = st.button("Run predictions", type="primary")

if run_clicked:
    st.subheader("Stage 1: Depression Severity Prediction")
    stage1_model = assets["stage1_model"]
    stage1_pred_num = int(stage1_model.predict(external_df)[0])
    stage1_proba = stage1_model.predict_proba(external_df)[0]

    stage1_prob_df = pd.DataFrame([{
        "P_minimal": stage1_proba[0],
        "P_mild": stage1_proba[1],
        "P_moderate": stage1_proba[2],
        "P_mod_severe": stage1_proba[3],
        "P_severe": stage1_proba[4],
    }])

    sev_col1, sev_col2 = st.columns([0.6, 0.4])
    with sev_col1:
        st.metric("Predicted severity class", SEVERITY_LABELS[stage1_pred_num])
    with sev_col2:
        st.metric("Top class probability", f"{stage1_proba[stage1_pred_num]:.3f}")

    stage1_prob_display = pd.DataFrame({
        "Severity": ["Minimal", "Mild", "Moderate", "Moderately severe", "Severe"],
        "Probability": stage1_proba,
    }).sort_values("Probability", ascending=False)
    st.dataframe(stage1_prob_display, use_container_width=True, hide_index=True)

    st.subheader("Stage 2: Symptom Predictions")

    stage2_configs = [
        ("sleep", "Sleep disturbance", assets["stage2_sleep_model"]),
        ("energy", "Low energy", assets["stage2_energy_model"]),
        ("appetite", "Appetite disturbance", assets["stage2_appetite_model"]),
        ("concentration", "Concentration difficulty", assets["stage2_concentration_model"]),
    ]

    symptom_rows = []
    for task_name, label, model in stage2_configs:
        reg_row = registry[registry["task"] == f"stage2_{task_name}"].iloc[0]
        pred, proba = predict_stage2(model, reg_row, external_df, stage1_prob_df)
        symptom_rows.append({
            "Symptom": label,
            "Predicted class": "Present" if pred == 1 else "Absent",
            "Probability of presence": round(proba, 3),
            "Feature set": reg_row["feature_set"],
        })

    symptom_df = pd.DataFrame(symptom_rows)
    st.dataframe(symptom_df, use_container_width=True, hide_index=True)

    st.subheader("What may have contributed most in this case")
    st.caption(
        "This section gives a simple case-level explanation based on the strongest features in each model and the values entered above. "
        "It should be read as a likely explanation of what the model relied on most, not as proof of what caused the symptom or severity."
    )

    case_tab1, case_tab2, case_tab3, case_tab4, case_tab5 = st.tabs([
        "Stage 1", "Sleep", "Energy", "Appetite", "Concentration"
    ])

    with case_tab1:
        for line in case_contributor_lines(assets["stage1_importance"], external_df, stage1_prob_df):
            st.markdown(f"- {line}")

    with case_tab2:
        for line in case_contributor_lines(assets["stage2_sleep_importance"], external_df, stage1_prob_df):
            st.markdown(f"- {line}")

    with case_tab3:
        for line in case_contributor_lines(assets["stage2_energy_importance"], external_df, stage1_prob_df):
            st.markdown(f"- {line}")

    with case_tab4:
        for line in case_contributor_lines(assets["stage2_appetite_importance"], external_df, stage1_prob_df):
            st.markdown(f"- {line}")

    with case_tab5:
        for line in case_contributor_lines(assets["stage2_concentration_importance"], external_df, stage1_prob_df):
            st.markdown(f"- {line}")

    st.subheader("Simple Explainability")
    st.caption("This section explains, in plain language, what the models relied on most when making predictions.")

    exp_tab1, exp_tab2, exp_tab3, exp_tab4, exp_tab5 = st.tabs([
        "Stage 1", "Sleep", "Energy", "Appetite", "Concentration"
    ])

    with exp_tab1:
        render_explainability_section("stage1", assets["stage1_importance"])

    with exp_tab2:
        render_explainability_section("sleep", assets["stage2_sleep_importance"])

    with exp_tab3:
        render_explainability_section("energy", assets["stage2_energy_importance"])

    with exp_tab4:
        render_explainability_section("appetite", assets["stage2_appetite_importance"])

    with exp_tab5:
        render_explainability_section("concentration", assets["stage2_concentration_importance"])

    st.subheader("Technical Notes")
    st.markdown(
        "- Stage 1 predicts five-level depression severity using the final cost-sensitive XGBoost model.\n"
        "- Stage 2 models predict selected symptoms. Only the appetite model uses the linked Stage 1 probability features.\n"
        "- The explainability section is written in plain language to help non-technical users understand what the model relied on most.\n"
        "- Feature importance reflects predictive usefulness, not definite causes of symptoms or severity."
    )
else:
    st.info("Enter the predictor values in the sidebar and click **Run predictions**.")

