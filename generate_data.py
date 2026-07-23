"""
generate_data.py
-----------------
Creates a synthetic dataset of students with study habits and a final
exam mark, with realistic (but noisy) relationships between them.

Run:
    python generate_data.py
Output:
    data/student_marks.csv
"""

import numpy as np
import pandas as pd
import os

np.random.seed(42)

N_STUDENTS = 500

# --- Feature generation ---------------------------------------------------
study_hours_per_week = np.clip(np.random.normal(12, 5, N_STUDENTS), 0, 40)
attendance_percentage = np.clip(np.random.normal(80, 12, N_STUDENTS), 30, 100)
previous_marks = np.clip(np.random.normal(65, 15, N_STUDENTS), 20, 100)
sleep_hours = np.clip(np.random.normal(6.5, 1.3, N_STUDENTS), 3, 10)
assignments_completed_pct = np.clip(np.random.normal(75, 18, N_STUDENTS), 0, 100)
extracurricular_hours = np.clip(np.random.normal(4, 3, N_STUDENTS), 0, 15)
parental_support = np.random.choice(
    ["Low", "Medium", "High"], size=N_STUDENTS, p=[0.25, 0.45, 0.30]
)
parental_support_score = pd.Series(parental_support).map(
    {"Low": 0, "Medium": 1, "High": 2}
).values

# --- Target generation (final marks) --------------------------------------
# Weighted combination of features + noise, loosely mimicking real drivers
# of exam performance. Chosen so the result naturally spans ~20-100.
final_marks = (
    5                                              # baseline
    + 1.0 * study_hours_per_week                   # study time matters a lot
    + 0.25 * attendance_percentage                 # attendance matters
    + 0.30 * previous_marks                        # prior performance is a strong signal
    + 0.08 * assignments_completed_pct             # completing work helps
    + 1.5 * parental_support_score                 # some support boost
    + 0.4 * sleep_hours                            # a little rest helps
    - 0.2 * extracurricular_hours                  # too many activities, slight drag
    + np.random.normal(0, 7, N_STUDENTS)           # random noise
)
final_marks = np.clip(final_marks, 0, 100)

df = pd.DataFrame({
    "study_hours_per_week": study_hours_per_week.round(1),
    "attendance_percentage": attendance_percentage.round(1),
    "previous_marks": previous_marks.round(1),
    "sleep_hours": sleep_hours.round(1),
    "assignments_completed_pct": assignments_completed_pct.round(1),
    "extracurricular_hours": extracurricular_hours.round(1),
    "parental_support": parental_support,
    "final_marks": final_marks.round(1),
})

os.makedirs("data", exist_ok=True)
out_path = os.path.join("data", "student_marks.csv")
df.to_csv(out_path, index=False)

print(f"Generated {len(df)} student records -> {out_path}")
print(df.head())
