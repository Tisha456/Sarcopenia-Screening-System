"""
Train Random Forest classifier for Sarcopenia Risk Screening
and save the model + preprocessing objects for use in the Streamlit app.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
import joblib

df = pd.read_csv("sarcopenia_data.csv")

# Encode categorical columns
le_sex = LabelEncoder()
le_activity = LabelEncoder()
le_protein = LabelEncoder()
le_target = LabelEncoder()

df["sex_enc"] = le_sex.fit_transform(df["sex"])
df["activity_enc"] = le_activity.fit_transform(df["physical_activity_level"])
df["protein_enc"] = le_protein.fit_transform(df["protein_intake_adequate"])
df["risk_enc"] = le_target.fit_transform(df["sarcopenia_risk"])

feature_cols = [
    "age", "sex_enc", "bmi", "grip_strength_kg", "gait_speed_mps",
    "calf_circumference_cm", "activity_enc", "protein_enc"
]

X = df[feature_cols]
y = df["risk_enc"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(
    n_estimators=200, max_depth=8, min_samples_leaf=5,
    random_state=42, class_weight="balanced"
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=le_target.classes_))

# Save everything the Streamlit app needs
joblib.dump(model, "rf_model.pkl")
joblib.dump(le_sex, "le_sex.pkl")
joblib.dump(le_activity, "le_activity.pkl")
joblib.dump(le_protein, "le_protein.pkl")
joblib.dump(le_target, "le_target.pkl")
joblib.dump(feature_cols, "feature_cols.pkl")
joblib.dump(X_train, "X_train.pkl")  # needed as SHAP background data

print("\nModel and encoders saved successfully.")
