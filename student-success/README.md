# Student Success Prediction & Analytics

I wanted to explore how attendance, study time and previous marks relate to student outcomes and compare several classifiers under the same conditions. The pipeline removes duplicates, handles missing values, engineers a study-to-attendance feature, scales numerical inputs and encodes categories. Preprocessing is fitted only on training data. SQLite is used to organize data and calculate group-level pass rates using SQL.

## Dataset
The default example is synthetic (700 unique records before cleaning), not a real institutional dataset. For your own data run `python main.py --csv students.csv`. Required columns: `attendance,study_hours,prior_marks,support,passed` (passed is 0 or 1). Do not include post-outcome or identifying features.

## Results
The demo compares logistic regression, decision tree, random forest, gradient boosting and naive Bayes with accuracy, precision, recall, F1 and confusion matrices. Random forest reached 82.29% accuracy on the synthetic holdout. Permutation importance describes associations, not causes. A real deployment needs independent validation and fairness checks.

## Run locally
From this project folder, create a virtual environment with `python -m venv .venv`, activate it (`.venv\Scripts\activate` on Windows or `source .venv/bin/activate` on macOS/Linux), then run:

```bash
pip install -r requirements.txt
python main.py
```
Generated plots and reports go to `outputs/`. The `example-results/` folder contains results from an actual local demo run.
