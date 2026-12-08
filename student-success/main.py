"""Compare student-outcome classifiers using the same held-out split."""
import argparse
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, ConfusionMatrixDisplay
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.inspection import permutation_importance


def demo():
    rng = np.random.default_rng(42)
    n = 700
    df = pd.DataFrame({'attendance':rng.uniform(40,100,n), 'study_hours':rng.uniform(0,25,n), 'prior_marks':rng.uniform(20,100,n), 'support':rng.choice(['yes','no'],n)})
    score = .35*df.attendance + .45*df.prior_marks + .8*df.study_hours + rng.normal(0,9,n)
    df['passed'] = (score >= 55).astype(int)
    df.loc[rng.choice(n,25,False),'attendance'] = np.nan
    return pd.concat([df,df.iloc[:5]],ignore_index=True)


def run(df, output):
    output.mkdir(parents=True,exist_ok=True)
    df = df.drop_duplicates().dropna(subset=['passed']).copy()
    for col in ['attendance','study_hours','prior_marks']:
        df[col] = pd.to_numeric(df[col],errors='coerce')
    df['study_per_attendance'] = df.study_hours / df.attendance.clip(lower=1)
    with sqlite3.connect(output/'students.sqlite') as con:
        df.to_sql('students',con,if_exists='replace',index=False)
        pd.read_sql_query('SELECT support, COUNT(*) AS students, AVG(passed) AS pass_rate FROM students GROUP BY support',con).to_csv(output/'sql_summary.csv',index=False)
    df.describe(include='all').to_csv(output/'eda.csv')
    df.groupby('passed').attendance.plot.hist(alpha=.5,legend=True)
    plt.xlabel('Attendance (%)'); plt.tight_layout(); plt.savefig(output/'attendance.png'); plt.close()
    X,y = df.drop(columns='passed'),df.passed.astype(int)
    a,b,c,d = train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
    num = X.select_dtypes(include='number').columns.tolist(); cat = [x for x in X if x not in num]
    prep = ColumnTransformer([('num',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),num),('cat',make_pipeline(SimpleImputer(strategy='most_frequent'),OneHotEncoder(handle_unknown='ignore',sparse_output=False)),cat)])
    models = {'logistic':LogisticRegression(max_iter=1000),'tree':DecisionTreeClassifier(random_state=42),'forest':RandomForestClassifier(n_estimators=100,random_state=42),'boosting':GradientBoostingClassifier(random_state=42),'naive_bayes':GaussianNB()}
    rows=[]; fitted={}
    for name,model in models.items():
        pipe=make_pipeline(prep,model); pipe.fit(a,c); pred=pipe.predict(b); fitted[name]=pipe
        rows.append([name,accuracy_score(d,pred),precision_score(d,pred,zero_division=0),recall_score(d,pred,zero_division=0),f1_score(d,pred,zero_division=0)])
        ConfusionMatrixDisplay.from_predictions(d,pred); plt.tight_layout(); plt.savefig(output/f'{name}_confusion.png'); plt.close()
    results=pd.DataFrame(rows,columns=['model','accuracy','precision','recall','f1']); results.to_csv(output/'metrics.csv',index=False)
    # Preselected forest for interpretation; held-out importance is descriptive, not causal.
    importance=permutation_importance(fitted['forest'],b,d,n_repeats=8,random_state=42,scoring='f1')
    pd.Series(importance.importances_mean,index=X.columns).sort_values().to_csv(output/'importance.csv'); pd.Series(importance.importances_mean,index=X.columns).sort_values().plot.barh(); plt.tight_layout(); plt.savefig(output/'importance.png'); plt.close()
    print(results.to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--csv',type=Path); p.add_argument('--output',type=Path,default=Path('outputs')); args=p.parse_args(); run(pd.read_csv(args.csv) if args.csv else demo(),args.output)
