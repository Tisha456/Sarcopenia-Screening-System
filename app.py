import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

st.set_page_config(page_title="Sarcopenia Screening System", page_icon="🦴", layout="centered")

# ---------- Load model + encoders ----------
@st.cache_resource
def load_artifacts():
    model = joblib.load("rf_model.pkl")
    le_sex = joblib.load("le_sex.pkl")
    le_activity = joblib.load("le_activity.pkl")
    le_protein = joblib.load("le_protein.pkl")
    le_target = joblib.load("le_target.pkl")
    feature_cols = joblib.load("feature_cols.pkl")
    X_train = joblib.load("X_train.pkl")
    explainer = shap.TreeExplainer(model)
    return model, le_sex, le_activity, le_protein, le_target, feature_cols, X_train, explainer

model, le_sex, le_activity, le_protein, le_target, feature_cols, X_train, explainer = load_artifacts()

readable_names = {
    "age": "Age",
    "sex_enc": "Sex",
    "bmi": "BMI",
    "grip_strength_kg": "Grip Strength",
    "gait_speed_mps": "Gait Speed",
    "calf_circumference_cm": "Calf Circumference",
    "activity_enc": "Physical Activity",
    "protein_enc": "Protein Intake",
}

CONFIDENCE_THRESHOLD = 0.50  # below this top-class probability -> flag as inconclusive


def get_shap_for_row(input_df, class_idx):
    shap_values = explainer.shap_values(input_df)
    if isinstance(shap_values, list):
        return shap_values[class_idx][0]
    return shap_values[0, :, class_idx]


def build_recovery_plan(top_feature, sv_value, protein_status, activity_status, gait_speed_val):
    """Generate a personalized recovery plan based on the top SHAP-driving factor."""
    plans = []

    if top_feature == "Protein Intake" or protein_status == "No":
        plans.append(
            "🍽️ **Nutrition:** Increase daily protein intake to ~1.2 g/kg body weight. "
            "Add dal, eggs, paneer, curd, or fish across meals — spread protein evenly through the day "
            "rather than one large portion."
        )
    if top_feature == "Physical Activity" or activity_status == "Low":
        plans.append(
            "🏋️ **Exercise:** Start resistance-based activity 3x/week — chair squats, resistance band exercises, "
            "or wall push-ups. Even 15–20 minutes builds meaningful muscle strength over time."
        )
    if top_feature == "Gait Speed" or gait_speed_val < 1.0:
        plans.append(
            "🚶 **Mobility & Balance:** Practice balance exercises (heel-to-toe walking, standing on one leg "
            "near support) to reduce fall risk alongside strength work."
        )
    if top_feature == "Grip Strength":
        plans.append(
            "✋ **Grip Strength:** Hand-grip exercises using a soft ball or grip trainer, 2–3x/week, "
            "can meaningfully improve upper-body strength over 8–12 weeks."
        )
    if not plans:
        plans.append(
            "✅ Maintain current activity and nutrition habits — they're currently supporting healthy muscle function."
        )
    return plans


def nutrition_target(bmi_val):
    if bmi_val < 18.5:
        return "Underweight — prioritize calorie-dense, protein-rich foods (nuts, dairy, eggs) to support both weight and muscle."
    elif bmi_val > 27:
        return "Above healthy range — focus on lean protein sources and reduce refined carbs, while maintaining resistance exercise to preserve muscle during any weight loss."
    else:
        return "Within healthy range — maintain balanced protein intake (~1.0–1.2 g/kg) to preserve current muscle mass."


def fall_risk_flag(gait_speed_val, pred_label):
    if gait_speed_val < 0.8:
        return "🔴 **Elevated fall risk** — gait speed below 0.8 m/s is a recognized clinical threshold linked to higher fall incidence. Recommend balance assessment and home safety review."
    elif gait_speed_val < 1.0:
        return "🟠 **Mild fall risk concern** — gait speed is below the general mobility benchmark (1.0 m/s). Monitor and encourage balance exercises."
    else:
        return "🟢 **Low fall risk** based on gait speed — continue regular mobility activity."


# ---------- Mode selector ----------
st.title("🦴 Sarcopenia Screening System")
st.caption("AI-assisted early screening for age-related muscle loss — SDG 3: Good Health & Well-being")

mode = st.radio(
    "Select Mode",
    options=["Individual Screening", "Community Health Worker Mode (Batch)"],
    horizontal=True
)
st.divider()

# =====================================================================================
# MODE 1: INDIVIDUAL SCREENING
# =====================================================================================
if mode == "Individual Screening":
    st.markdown(
        "This tool estimates sarcopenia risk from simple, low-cost inputs "
        "(no imaging required) and explains *why* using SHAP, so results are "
        "interpretable for health workers — not a black box."
    )
    st.divider()

    st.subheader("Patient Details")
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age (years)", min_value=45, max_value=100, value=65)
        sex = st.selectbox("Sex", options=list(le_sex.classes_))
        bmi = st.number_input("BMI", min_value=14.0, max_value=40.0, value=23.5, step=0.1)
        grip_strength = st.number_input("Grip Strength (kg)", min_value=5.0, max_value=55.0, value=25.0, step=0.5)

    with col2:
        gait_speed = st.number_input("Gait Speed (m/s)", min_value=0.2, max_value=1.6, value=1.0, step=0.05)
        calf_circumference = st.number_input("Calf Circumference (cm)", min_value=22.0, max_value=45.0, value=33.0, step=0.5)
        activity = st.selectbox("Physical Activity Level", options=list(le_activity.classes_))
        protein = st.selectbox("Adequate Protein Intake?", options=list(le_protein.classes_))

    st.divider()

    if st.button("🔍 Screen for Sarcopenia Risk", type="primary", use_container_width=True):
        input_dict = {
            "age": age,
            "sex_enc": le_sex.transform([sex])[0],
            "bmi": bmi,
            "grip_strength_kg": grip_strength,
            "gait_speed_mps": gait_speed,
            "calf_circumference_cm": calf_circumference,
            "activity_enc": le_activity.transform([activity])[0],
            "protein_enc": le_protein.transform([protein])[0],
        }
        input_df = pd.DataFrame([input_dict])[feature_cols]

        pred_enc = model.predict(input_df)[0]
        pred_proba = model.predict_proba(input_df)[0]
        pred_label = le_target.inverse_transform([pred_enc])[0]
        top_proba = pred_proba[pred_enc]

        # ---------- Result ----------
        st.subheader("Screening Result")

        if top_proba < CONFIDENCE_THRESHOLD:
            st.warning(
                f"⚠️ **Inconclusive result** (model confidence: {top_proba:.0%}). "
                "This case is borderline — recommend clinical follow-up for a definitive assessment "
                "rather than relying on this screening alone."
            )
        else:
            color_map = {"Low": "green", "Moderate": "orange", "High": "red"}
            st.markdown(f"### Risk Level: :{color_map[pred_label]}[**{pred_label}**]  ({top_proba:.0%} confidence)")

        proba_df = pd.DataFrame({
            "Risk Category": le_target.classes_,
            "Probability": pred_proba
        }).sort_values("Probability", ascending=False)
        st.bar_chart(proba_df.set_index("Risk Category"))

        # ---------- SHAP Explanation ----------
        st.subheader("Why this result? (Explainable AI)")
        st.caption("Shows which factors pushed the prediction toward this risk category.")

        sv = get_shap_for_row(input_df, pred_enc)
        shap_df = pd.DataFrame({
            "Feature": [readable_names[f] for f in feature_cols],
            "Impact": sv
        }).sort_values("Impact", key=abs, ascending=True)

        fig, ax = plt.subplots(figsize=(6, 4))
        colors = ["#d62728" if v > 0 else "#2ca02c" for v in shap_df["Impact"]]
        ax.barh(shap_df["Feature"], shap_df["Impact"], color=colors)
        ax.set_xlabel("SHAP value (impact on predicted risk)")
        ax.set_title(f"Feature contributions toward '{pred_label}' risk")
        st.pyplot(fig)

        st.caption(
            "🔴 Red bars push risk higher · 🟢 Green bars push risk lower. "
            "This lets a health worker see exactly which clinical factor is driving the result."
        )

        top_feature = shap_df.iloc[-1]["Feature"]  # largest absolute impact

        # ---------- NEW: Personalized Recovery Plan ----------
        st.subheader("🎯 Personalized Recovery Plan")
        st.caption(f"Generated based on your top contributing factor: **{top_feature}**")
        for item in build_recovery_plan(top_feature, sv, protein, activity, gait_speed):
            st.info(item)

        # ---------- NEW: Nutrition Planner ----------
        st.subheader("🥗 Nutrition Guidance")
        st.write(nutrition_target(bmi))

        # ---------- NEW: Fall Risk Prediction ----------
        st.subheader("⚠️ Fall Risk Assessment")
        st.write(fall_risk_flag(gait_speed, pred_label))

        # ---------- Clinical Referral ----------
        st.subheader("Suggested Next Step")
        if pred_label == "High":
            st.error("Refer for clinical evaluation: grip strength test, gait assessment, and nutrition counseling recommended.")
        elif pred_label == "Moderate":
            st.warning("Recommend monitoring: resistance exercise, protein-rich diet, and re-screening in 3–6 months.")
        else:
            st.success("Low risk — continue regular physical activity and balanced nutrition. Re-screen annually.")

        st.caption("⚕️ This tool is a **screening aid only**, not a diagnostic device. All Moderate/High results should be confirmed through clinical evaluation.")

# =====================================================================================
# MODE 2: COMMUNITY HEALTH WORKER MODE (BATCH)
# =====================================================================================
else:
    st.markdown(
        "**Batch screening for health camps.** Upload a CSV of multiple patients to screen everyone at once — "
        "designed for community/ASHA workers running screening camps in rural or Tier 2/3 areas."
    )

    st.info(
        "CSV columns required: `age, sex, bmi, grip_strength_kg, gait_speed_mps, calf_circumference_cm, "
        "physical_activity_level, protein_intake_adequate`\n\n"
        "`sex`: Male/Female · `physical_activity_level`: Low/Moderate/High · `protein_intake_adequate`: Yes/No"
    )

    # Sample template download
    sample_df = pd.DataFrame({
        "age": [68, 74],
        "sex": ["Male", "Female"],
        "bmi": [22.5, 19.8],
        "grip_strength_kg": [24.0, 15.0],
        "gait_speed_mps": [1.05, 0.72],
        "calf_circumference_cm": [33.5, 30.0],
        "physical_activity_level": ["Moderate", "Low"],
        "protein_intake_adequate": ["Yes", "No"]
    })
    st.download_button(
        "📥 Download Sample CSV Template",
        data=sample_df.to_csv(index=False),
        file_name="sarcopenia_batch_template.csv",
        mime="text/csv"
    )

    uploaded_file = st.file_uploader("Upload Patient CSV", type=["csv"])

    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)

        try:
            proc_df = batch_df.copy()
            proc_df["sex_enc"] = le_sex.transform(proc_df["sex"])
            proc_df["activity_enc"] = le_activity.transform(proc_df["physical_activity_level"])
            proc_df["protein_enc"] = le_protein.transform(proc_df["protein_intake_adequate"])

            X_batch = proc_df[feature_cols]
            preds_enc = model.predict(X_batch)
            preds_proba = model.predict_proba(X_batch)
            preds_label = le_target.inverse_transform(preds_enc)
            confidence = preds_proba[np.arange(len(preds_enc)), preds_enc]

            batch_df["Risk Level"] = preds_label
            batch_df["Confidence"] = (confidence * 100).round(1).astype(str) + "%"
            batch_df["Fall Risk"] = [
                "High" if g < 0.8 else ("Moderate" if g < 1.0 else "Low")
                for g in batch_df["gait_speed_mps"]
            ]

            # Sort so High risk patients appear first — priority triage for the health worker
            risk_order = {"High": 0, "Moderate": 1, "Low": 2}
            batch_df["_sort"] = batch_df["Risk Level"].map(risk_order)
            batch_df = batch_df.sort_values("_sort").drop(columns="_sort")

            st.subheader("Screening Results (sorted by priority — High risk first)")

            def highlight_risk(row):
                color = {"High": "background-color: #ffcccc",
                         "Moderate": "background-color: #fff3cd",
                         "Low": "background-color: #d4edda"}
                return [color.get(row["Risk Level"], "")] * len(row)

            st.dataframe(batch_df.style.apply(highlight_risk, axis=1), use_container_width=True)

            n_high = (batch_df["Risk Level"] == "High").sum()
            n_mod = (batch_df["Risk Level"] == "Moderate").sum()
            n_low = (batch_df["Risk Level"] == "Low").sum()
            c1, c2, c3 = st.columns(3)
            c1.metric("🔴 High Risk", n_high)
            c2.metric("🟠 Moderate Risk", n_mod)
            c3.metric("🟢 Low Risk", n_low)

            st.download_button(
                "📤 Download Results CSV",
                data=batch_df.to_csv(index=False),
                file_name="sarcopenia_batch_results.csv",
                mime="text/csv"
            )

        except Exception as e:
            st.error(f"Error processing file — please check your CSV matches the required format. ({e})")

st.divider()
st.caption("Prototype for MEDHA MEDITHON 2026 · Not a diagnostic device — screening aid only.")
