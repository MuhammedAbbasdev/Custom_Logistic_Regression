# Logistic Regression Custom

Custom (from-scratch) Logistic Regression used to predict whether a student is **At Risk** based on attendance, study habits, previous performance, and lifestyle factors — no `sklearn` classification model used.

## Setup

```bash
pip install -r requirements.txt
```

(Optional) generate a sample dataset for local testing:

```bash
python data_generator.py --rows 300 --seed 42 --out data/student_risk_sample.csv
```

## Run

```bash
python main.py --data data/student_risk_sample.csv --target at_risk --epochs 2000 --lr 0.05 --threshold auto
```

## CSV Format Expected

| Column | Type |
|---|---|
| student_id | text/int (not used as a feature) |
| attendance_percentage | 0–100 |
| study_hours_per_week | 0–50 |
| previous_exam_score | 0–100 |
| assignments_completed | 0–20 |
| late_submissions | 0–20 |
| class_participation_score | 0–10 |
| sleep_hours_per_day | 0–12 |
| internet_access | Yes/No |
| part_time_job | Yes/No |
| at_risk | 0/1 (target) |

## Example Local Test Results

```
Threshold comparison on validation data:
Threshold Accuracy Precision Recall F1
0.30      0.84     0.78      0.82   0.80
0.50      0.87     0.92      0.71   0.80
0.70      0.78     1.00      0.41   0.58

Best threshold selected: 0.50

Final test results:
TP: 9 | TN: 27 | FP: 4 | FN: 5
Accuracy: 0.80
Precision: 0.69
Recall: 0.64
F1 Score: 0.67
Log Loss: 0.42
```

## Why This Threshold

Threshold 0.5 was selected because it produced the highest F1 score on the **validation** set (0.80, tied with 0.30). Between the two tied options, 0.5 is the more standard operating point and gives a much better precision/recall balance (0.92/0.71) than 0.30 (0.78/0.82) — avoiding excess false positives while still catching most at-risk students. The `--threshold auto` flag always re-selects the best threshold on whatever validation split is generated from the given data, so this isn't hard-coded.

## Project Structure

```
Logistic-Regression-Custom/
├── README.md
├── requirements.txt
├── main.py
├── logistic_regression.py
├── preprocessing.py
├── metrics.py
├── data_generator.py
├── data/
│   └── student_risk_sample.csv
├── outputs/
│   ├── predictions.csv
│   ├── metrics.json
│   ├── threshold_comparison.csv
│   └── loss_curve.png
└── .gitignore
```
