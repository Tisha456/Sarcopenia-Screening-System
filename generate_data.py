"""
Synthetic Sarcopenia Screening Dataset Generator
--------------------------------------------------
Based on widely-cited AWGS (Asian Working Group for Sarcopenia) 2019
and EWGSOP2 clinical cutoffs:

- Grip strength: Male < 28 kg, Female < 18 kg  -> low muscle strength
- Gait speed:    < 1.0 m/s                      -> low physical performance
- Calf circumference: Male < 34 cm, Female < 33 cm -> low muscle mass proxy
- Age: risk increases sharply after 60
- BMI: low BMI (<18.5) increases risk; sarcopenic obesity also possible

Risk label logic (simplified clinical rule, used to generate ground truth
for training a model that then LEARNS these patterns from data):
    - Count how many of the 3 core criteria (grip strength, gait speed,
      calf circumference) are abnormal.
    - 0 abnormal  -> Low risk
    - 1 abnormal  -> Moderate risk
    - 2-3 abnormal -> High risk
    - Age and BMI act as modifiers (add small probabilistic noise so the
      dataset isn't perfectly rule-based -> makes it realistic for ML).
"""

import numpy as np
import pandas as pd

np.random.seed(42)
N = 1500  # number of synthetic patients

def generate_dataset(n=N):
    sex = np.random.choice(["Male", "Female"], size=n, p=[0.48, 0.52])
    age = np.random.randint(45, 90, size=n)

    # BMI: roughly normal distribution centered ~24, some low/high outliers
    bmi = np.clip(np.random.normal(24, 4.2, size=n), 14, 40)

    # Grip strength (kg) - correlated with age (older -> weaker) and sex
    base_grip = np.where(sex == "Male", 34, 22)
    age_decline = (age - 45) * np.where(sex == "Male", 0.28, 0.16)
    grip_strength = np.clip(
        base_grip - age_decline + np.random.normal(0, 3.5, size=n), 5, 55
    )

    # Gait speed (m/s) - declines with age, slightly with low BMI/high age
    gait_speed = np.clip(
        1.3 - (age - 45) * 0.007 + np.random.normal(0, 0.15, size=n), 0.2, 1.6
    )

    # Calf circumference (cm) - correlated with BMI and age
    base_calf = np.where(sex == "Male", 36, 34)
    calf_circumference = np.clip(
        base_calf - (age - 45) * 0.05 + (bmi - 24) * 0.3
        + np.random.normal(0, 2.2, size=n), 22, 45
    )

    # Lifestyle / risk-modifier features (useful extra signals + SHAP variety)
    physical_activity_level = np.random.choice(
        ["Low", "Moderate", "High"], size=n, p=[0.35, 0.45, 0.20]
    )
    protein_intake_adequate = np.random.choice(
        ["No", "Yes"], size=n, p=[0.4, 0.6]
    )

    # --- Apply clinical cutoffs to build ground-truth risk label ---
    grip_cutoff = np.where(sex == "Male", 28, 18)
    calf_cutoff = np.where(sex == "Male", 34, 33)

    low_grip = grip_strength < grip_cutoff
    low_gait = gait_speed < 1.0
    low_calf = calf_circumference < calf_cutoff

    abnormal_count = low_grip.astype(int) + low_gait.astype(int) + low_calf.astype(int)

    # Modifiers: older age, low activity, poor protein intake nudge risk up
    risk_score = abnormal_count.astype(float)
    risk_score += (age > 75) * 0.4
    risk_score += (physical_activity_level == "Low") * 0.3
    risk_score += (protein_intake_adequate == "No") * 0.3
    risk_score += np.random.normal(0, 0.3, size=n)  # noise for realism

    risk_label = pd.cut(
        risk_score, bins=[-np.inf, 0.7, 1.6, np.inf],
        labels=["Low", "Moderate", "High"]
    )

    df = pd.DataFrame({
        "age": age,
        "sex": sex,
        "bmi": np.round(bmi, 1),
        "grip_strength_kg": np.round(grip_strength, 1),
        "gait_speed_mps": np.round(gait_speed, 2),
        "calf_circumference_cm": np.round(calf_circumference, 1),
        "physical_activity_level": physical_activity_level,
        "protein_intake_adequate": protein_intake_adequate,
        "sarcopenia_risk": risk_label
    })
    return df

if __name__ == "__main__":
    df = generate_dataset()
    df.to_csv("sarcopenia_data.csv", index=False)
    print(df["sarcopenia_risk"].value_counts())
    print(df.head())
    print(f"\nSaved {len(df)} rows to sarcopenia_data.csv")
