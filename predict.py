"""
predict.py
----------
Loads the trained model and predicts final marks for a new student.
Edit the `new_student` dictionary below with real values, or pass them
via command-line arguments.

Run (using defaults in the script):
    python predict.py

Run (custom values):
    python predict.py --study_hours 15 --attendance 90 --previous_marks 70 \
        --sleep 7 --assignments 85 --extracurricular 3 --parental_support High
"""

import argparse
import os
import joblib
import pandas as pd

MODEL_PATH = os.path.join("models", "best_model.joblib")


def parse_args():
    parser = argparse.ArgumentParser(description="Predict a student's final marks")
    parser.add_argument("--study_hours", type=float, default=14.0)
    parser.add_argument("--attendance", type=float, default=85.0)
    parser.add_argument("--previous_marks", type=float, default=68.0)
    parser.add_argument("--sleep", type=float, default=7.0)
    parser.add_argument("--assignments", type=float, default=80.0)
    parser.add_argument("--extracurricular", type=float, default=3.0)
    parser.add_argument(
        "--parental_support",
        type=str,
        default="Medium",
        choices=["Low", "Medium", "High"],
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"{MODEL_PATH} not found. Run `python train_model.py` first."
        )

    model = joblib.load(MODEL_PATH)

    new_student = pd.DataFrame([{
        "study_hours_per_week": args.study_hours,
        "attendance_percentage": args.attendance,
        "previous_marks": args.previous_marks,
        "sleep_hours": args.sleep,
        "assignments_completed_pct": args.assignments,
        "extracurricular_hours": args.extracurricular,
        "parental_support": args.parental_support,
    }])

    prediction = model.predict(new_student)[0]
    prediction = max(0, min(100, prediction))

    print("Input:")
    print(new_student.to_string(index=False))
    print(f"\nPredicted final marks: {prediction:.1f} / 100")


if __name__ == "__main__":
    main()
