
import os
import joblib
import pandas as pd
import numpy as np
import shap

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("src/dataset/social-media-engagement.csv")
df = df.drop_duplicates().copy()

df["Posting_Hour"] = pd.to_datetime(
    df["Posting_Time"], format="%H:%M", errors="coerce"
).dt.hour

df["Post_Date"] = pd.to_datetime(df["Post_Date"], errors="coerce")
df["Post_Month"] = df["Post_Date"].dt.month
df["Post_Day"] = df["Post_Date"].dt.day_of_week

features = [
    "Platform",
    "Content_Type",
    "Topic",
    "Hashtag_Count",
    "Caption_Length",
    "Image_Video",
    "Posting_Hour",
    "Post_Month",
    "Post_Day",
    "Followers",
    "Campaign",
    "Sentiment_Score"
]

X = df[features]
y = df["Reach"]
groups = df["Account_ID"]

numeric_features = X.select_dtypes(include=np.number).columns.tolist()
categorical_features = X.select_dtypes(exclude=np.number).columns.tolist()

preprocessor = ColumnTransformer([
    ("numeric", SimpleImputer(strategy="median"), numeric_features),
    ("categorical", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical_features)
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=150,
        max_depth=15,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    ))
])

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(splitter.split(X, y, groups=groups))

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]
y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

print("Training Random Forest model...")

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\nACCOUNT-LEVEL MODEL RESULTS")
print("---------------------------")
print("Dataset rows:", len(df))
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))
print("Training accounts:", groups.iloc[train_idx].nunique())
print("Testing accounts:", groups.iloc[test_idx].nunique())
print("MAE:", mean_absolute_error(y_test, predictions))
print("RMSE:", np.sqrt(mean_squared_error(y_test, predictions)))
print("R2 Score:", r2_score(y_test, predictions))

preprocessor_fitted = model.named_steps["preprocessor"]
random_forest = model.named_steps["regressor"]

X_train_transformed = preprocessor_fitted.transform(X_train)
feature_names = preprocessor_fitted.get_feature_names_out()

explainer = shap.TreeExplainer(random_forest)

os.makedirs("src/models", exist_ok=True)

joblib.dump(model, "src/models/reach_model.pkl")
joblib.dump(explainer, "src/models/shap_explainer.pkl")
joblib.dump(feature_names, "src/models/feature_names.pkl")

print("\nFINAL MODEL AND SHAP EXPLAINER SAVED")
print("------------------------------------")
print("src/models/reach_model.pkl")
print("src/models/shap_explainer.pkl")
print("src/models/feature_names.pkl")
print("\nTRAINING COMPLETED SUCCESSFULLY")
