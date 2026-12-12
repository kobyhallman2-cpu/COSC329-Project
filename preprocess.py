import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder,  MinMaxScaler
from sklearn.compose import ColumnTransformer
from imblearn.over_sampling import SMOTE

data = pd.read_csv("student_features.csv")

# Handle missing categorical values
data["imd_band"] =data["imd_band"].fillna("Unknown")

# Handle missing numerical values
columns = [
    "total_clicks",
    "active_days",
    "avg_daily_clicks",
    "avg_score",
    "num_assessments",
    "min_score",
    "max_score",
    "total_forum_clicks",
    "active_forum_days"
]

data[columns] =data[columns].fillna(0)

# Remove unnecessary columns
data = data.drop(columns=["id_student","final_result"])

# Check missing values
print("\nMissing values:")
print(data.isnull().sum())

print("\nDataset shape:",data.shape)

# Separate features and target
X = data.drop(columns=["at_risk"])
y = data["at_risk"]

print("\nFeatures shape:",X.shape)
print("Target shape:",y.shape)

print("\nPreprocessing completed successfully.")

categoricalFeatures = [
    "code_module",
    "code_presentation",
    "gender",
    "region",
    "highest_education",
    "imd_band",
    "age_band",
    "disability"
]

numericalFeatures = [
    "num_of_prev_attempts",
    "studied_credits",
    "total_clicks",
    "active_days",
    "avg_daily_clicks",
    "avg_score",
    "num_assessments",
    "min_score",
    "max_score",
    "date_registration",
    "total_forum_clicks",
"active_forum_days"
]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state= 28,
    stratify=y
)

print("\nTraining shape:",X_train.shape)
print("Testing shape:",X_test.shape)

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nTesting class distribution:")
print(y_test.value_counts())

preprocessor = ColumnTransformer(
    transformers=[
        ("num",MinMaxScaler(),numericalFeatures),
        ("cat",OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ),categoricalFeatures)
    ]
)

#print("\nPreprocessor created successfully.")

# Encode and scale features
X_trainProcessed =preprocessor.fit_transform(X_train)
X_testProcessed =preprocessor.transform(X_test)

# Apply SMOTE to training data
smote = SMOTE(sampling_strategy="minority",random_state=28)

X_train_sm, y_train_sm = smote.fit_resample(
    X_trainProcessed, y_train
)

print("\nBefore SMOTE:")
print(y_train.value_counts())

print("\nAfter SMOTE:")
print(y_train_sm.value_counts())

print("\nTraining shape after SMOTE:")
print(X_train_sm.shape)

print("\nSMOTE completed successfully.")