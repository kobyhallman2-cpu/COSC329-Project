from preprocess import (
    X_train_sm,
    y_train_sm,
    X_testProcessed,
    y_test
)

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

models = {
    "Random Forest":RandomForestClassifier(random_state=28),
    "XGBoost": XGBClassifier(random_state=28),
    "Logistic Regression":LogisticRegression(max_iter=1000),
    "SVM": SVC( random_state=28),
    "Naive Bayes": GaussianNB()
}

# Train and evaluate models
for name, model in models.items():

    print("\nTraining:",name)

    model.fit(X_train_sm,y_train_sm)

    y_pred = model.predict(X_testProcessed)
    if name =="SVM":
        y_prob = model.decision_function(X_testProcessed)
    else:
        y_prob = model.predict_proba(X_testProcessed)[:,1]

    print("Precision:",precision_score(y_test, y_pred))
    print("Recall:",recall_score(y_test,y_pred))
    print("F1 Score:", f1_score(y_test,y_pred))
    print("ROC-AUC:",roc_auc_score(y_test, y_prob))