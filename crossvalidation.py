import pandas as pd

from preprocess import X_train, y_train, preprocessor

from sklearn.model_selection import KFold, cross_validate
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline


models = {
    "Random Forest": RandomForestClassifier(random_state=28),
    "XGBoost":XGBClassifier(random_state=28),
    "Logistic Regression":LogisticRegression(max_iter=1000),
    "SVM": SVC(),
    "Naive Bayes":GaussianNB()}

metrics = ["precision", "recall","f1","roc_auc"]

results =[]


for trial in range(25):

    print("\nTrial:", trial + 1, "/ 25")

  
    cv = KFold(n_splits=10, shuffle=True, random_state=trial)

    for name, model in models.items():

        print("Evaluating:",name)

        pipeline = Pipeline([
            ("preprocessor",preprocessor),
            ("smote", SMOTE(random_state=28)),
            ("model",model) ])

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=metrics )

        results.append({
            "Trial": trial+1,
            "Model": name,
            "Precision":scores["test_precision"].mean(),
            "Recall": scores["test_recall"].mean(),
            "F1": scores["test_f1"].mean(),
            "ROC-AUC":scores["test_roc_auc"].mean()})


results = pd.DataFrame(results)

results.to_csv("cross_validation_results.csv",index=False)


summary = results.groupby("Model")[
    ["Precision", "Recall","F1","ROC-AUC"]].agg(["mean","std"])

print("\nFinal cross-validation results:")
print(summary.round(4).to_string())


summary.to_csv("cross_validation_summary.csv")

print("\nEvaluation completed successfully.")