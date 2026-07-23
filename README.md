# Student Marks Analyzer (ML)

Predicts a student's final exam marks from study habits (study hours,
attendance, previous marks, sleep, assignments completed, extracurricular
hours, and parental support level).

## Project structure

```
student-marks-analyzer/
├── generate_data.py     # creates a synthetic dataset
├── train_model.py       # trains + compares models, saves the best one
├── predict.py           # predicts marks for a new student
├── requirements.txt
├── data/                # generated CSV goes here
├── models/               # trained model (.joblib) goes here
└── outputs/              # charts (heatmap, predictions, feature importance)
```

## Setup in VS Code

1. **Open the folder**: `File > Open Folder...` and select `student-marks-analyzer`.
2. **Create a virtual environment** (Terminal in VS Code, `Ctrl+` `` ` ``):
   ```bash
   python -m venv venv
   ```
   Activate it:
   - Windows: `venv\Scripts\activate`
   - Mac/Linux: `source venv/bin/activate`
3. VS Code may prompt you to select this venv as the Python interpreter —
   click "Yes" (or use `Ctrl+Shift+P` → "Python: Select Interpreter").
4. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Run it

```bash
python generate_data.py    # creates data/student_marks.csv
python train_model.py      # trains models, prints metrics, saves charts + best model
python predict.py          # predicts marks for an example student
```

To predict for a specific student, pass your own values:
```bash
python predict.py --study_hours 20 --attendance 95 --previous_marks 82 \
    --sleep 7.5 --assignments 90 --extracurricular 2 --parental_support High
```

## What you get

![correlation_heatmap](outputs/correlation_heatmap.png) — how each feature relates to final marks
![prediction_vs_actual.png](outputs/predicted_vs_actual.png) — how well the model predicts on unseen students
![feature_importance](outputs/feature_importance.png) — which factors matter most (Random Forest)
![best_model] (models/best_model.joblib)— the trained model, reusable via `predict.py`

## Using your own real data instead

Replace `data/student_marks.csv` with your own file, keeping these exact
column names (or edit `NUMERIC_FEATURES` / `CATEGORICAL_FEATURES` in
`train_model.py` to match your columns):

`study_hours_per_week, attendance_percentage, previous_marks, sleep_hours,
assignments_completed_pct, extracurricular_hours, parental_support, final_marks`

Then just run `python train_model.py` again — no other changes needed.

## How it works (short version)

- Two models are trained and compared: **Linear Regression** (simple,
  interpretable) and **Random Forest Regressor** (handles non-linear
  patterns better, usually more accurate).
- The one with the higher R² score on held-out test data is automatically
  saved as `models/best_model.joblib`.
- `predict.py` loads that saved model to score new students without
  retraining.
