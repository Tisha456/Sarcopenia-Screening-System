# Sarcopenia Screening System — Build & Run Guide

## Step 1: Install Python (if not already installed)
Download from python.org — version 3.9+ recommended.

## Step 2: Open this folder in a terminal / VS Code
cd sarcopenia_screening_system

## Step 3: Install dependencies
pip install -r requirements.txt

## Step 4: (Optional) Regenerate data/model — not required, .pkl files already included
python generate_data.py
python train_model.py

## Step 5: Run the app
streamlit run app.py

It will open automatically in your browser at http://localhost:8501

## Step 6: Test it
- Try "Individual Screening" mode: enter sample patient details, click "Screen for Sarcopenia Risk"
- Try "Community Health Worker Mode": download the sample CSV template, upload it, see batch results

## Step 7: Record your demo
Screen-record yourself using the app for your 5-minute Medithon video.

## Features included
1. Core ML screening (Random Forest, 84% accuracy)
2. SHAP explainability
3. Personalized Recovery Plan (diet/exercise suggestions from top risk factor)
4. Nutrition Guidance (based on BMI)
5. Fall Risk Assessment (based on gait speed)
6. Confidence/uncertainty flagging on borderline cases
7. Community Health Worker batch CSV screening mode

## Important note for your pitch
Trained on synthetic data grounded in real clinical cutoffs (AWGS 2019 sarcopenia
criteria) — not real patient records. This is a screening aid, not a diagnostic device.
