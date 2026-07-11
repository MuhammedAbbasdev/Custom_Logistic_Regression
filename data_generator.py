"""
data_generator.py
------------------
Generates a synthetic student_risk_sample.csv for local testing.
This is optional/helper code, not part of the model itself.

The risk label is generated from a weighted combination of features
plus random noise, so the relationship is learnable (not purely
random) but not a simple hard-coded rule either.
"""

import argparse
import numpy as np
import pandas as pd


def generate_dataset(n_rows=300, seed=42):
    rng = np.random.default_rng(seed)

    student_ids = [f"S{str(i+1).zfill(3)}" for i in range(n_rows)]

    attendance_percentage = np.clip(rng.normal(75, 15, n_rows), 0, 100)
    study_hours_per_week = np.clip(rng.normal(12, 6, n_rows), 0, 50)
    previous_exam_score = np.clip(rng.normal(65, 18, n_rows), 0, 100)
    assignments_completed = np.clip(rng.normal(14, 4, n_rows), 0, 20).round()
    late_submissions = np.clip(rng.poisson(3, n_rows), 0, 20)
    class_participation_score = np.clip(rng.normal(6, 2, n_rows), 0, 10)
    sleep_hours_per_day = np.clip(rng.normal(6.5, 1.5, n_rows), 0, 12)
    internet_access = rng.choice(["Yes", "No"], size=n_rows, p=[0.85, 0.15])
    part_time_job = rng.choice(["Yes", "No"], size=n_rows, p=[0.3, 0.7])

    # Build a latent "risk score" from weighted, normalized factors.
    risk_score = (
        -0.05 * (attendance_percentage - 75)
        - 0.15 * (study_hours_per_week - 12)
        - 0.04 * (previous_exam_score - 65)
        - 0.10 * (assignments_completed - 14)
        + 0.15 * (late_submissions - 3)
        - 0.20 * (class_participation_score - 6)
        - 0.10 * (sleep_hours_per_day - 6.5)
        + np.where(part_time_job == "Yes", 0.6, 0.0)
        + np.where(internet_access == "No", 0.5, 0.0)
        + rng.normal(0, 1.0, n_rows)  # noise
    )

    probability = 1 / (1 + np.exp(-risk_score))
    at_risk = (probability > np.quantile(probability, 0.70)).astype(int)  # ~30% at-risk

    df = pd.DataFrame({
        "student_id": student_ids,
        "attendance_percentage": attendance_percentage.round(2),
        "study_hours_per_week": study_hours_per_week.round(2),
        "previous_exam_score": previous_exam_score.round(2),
        "assignments_completed": assignments_completed.astype(int),
        "late_submissions": late_submissions.astype(int),
        "class_participation_score": class_participation_score.round(2),
        "sleep_hours_per_day": sleep_hours_per_day.round(2),
        "internet_access": internet_access,
        "part_time_job": part_time_job,
        "at_risk": at_risk,
    })

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic student risk dataset")
    parser.add_argument("--rows", type=int, default=300, help="Number of rows to generate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--out", type=str, default="data/student_risk_sample.csv", help="Output CSV path")
    args = parser.parse_args()

    df = generate_dataset(n_rows=args.rows, seed=args.seed)
    df.to_csv(args.out, index=False)
    print(f"Generated {args.rows} rows -> {args.out}")
    print(f"At-risk ratio: {df['at_risk'].mean():.2%}")
