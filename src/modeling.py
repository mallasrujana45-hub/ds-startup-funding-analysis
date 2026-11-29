
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
    FunctionTransformer
)
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    roc_auc_score
)


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "startup_funding_feature_engineered.csv"
)

MODEL_PATH = (
    PROJECT_DIR
    / "models"
    / "random_forest_model.joblib"
)


# --------------------------------------------------
# 2. LOAD FEATURE-ENGINEERED DATASET
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# --------------------------------------------------
# 3. SELECT INDUSTRY CATEGORIES
# --------------------------------------------------

industry_counts = df[
    df["Industry_Grouped"] != "Unknown"
]["Industry_Grouped"].value_counts()

selected_industries = industry_counts[
    industry_counts >= 10
].index

model_df = df[
    df["Industry_Grouped"].isin(selected_industries)
].copy()

print("\nModel dataset shape:", model_df.shape)
print(
    "Number of industries:",
    model_df["Industry_Grouped"].nunique()
)


# --------------------------------------------------
# 4. SELECT INPUT FEATURES AND TARGET
# --------------------------------------------------

selected_features = [
    "Year",
    "Month",
    "City_Grouped",
    "Investment_Type_Grouped",
    "Amount_Cleaned",
    "SubVertical_Cleaned"
]

X = model_df[selected_features]
y = model_df["Industry_Grouped"]

print("\nInput features shape:", X.shape)
print("Target variable shape:", y.shape)


# --------------------------------------------------
# 5. SPLIT TRAINING AND TESTING DATA
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)


# --------------------------------------------------
# 6. DATA PREPROCESSING
# --------------------------------------------------

numerical_features = ["Year", "Month"]
amount_feature = ["Amount_Cleaned"]

categorical_features = [
    "City_Grouped",
    "Investment_Type_Grouped",
    "SubVertical_Cleaned"
]

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

amount_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("log", FunctionTransformer(np.log1p)),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numerical_features),
    ("amount", amount_transformer, amount_feature),
    ("cat", categorical_transformer, categorical_features)
])


# --------------------------------------------------
# 7. LOGISTIC REGRESSION
# --------------------------------------------------

logistic_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ))
])

logistic_model.fit(X_train, y_train)

y_pred_logistic = logistic_model.predict(X_test)

print("\nLogistic Regression trained successfully!")


# --------------------------------------------------
# 8. DECISION TREE CLASSIFIER
# --------------------------------------------------

decision_tree_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", DecisionTreeClassifier(
        random_state=42,
        class_weight="balanced"
    ))
])

decision_tree_model.fit(X_train, y_train)

y_pred_tree = decision_tree_model.predict(X_test)

print("Decision Tree trained successfully!")


# --------------------------------------------------
# 9. RANDOM FOREST CLASSIFIER
# --------------------------------------------------

random_forest_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    ))
])

random_forest_model.fit(X_train, y_train)

y_pred_forest = random_forest_model.predict(X_test)

print("Random Forest trained successfully!")


# --------------------------------------------------
# 10. SAVE RANDOM FOREST MODEL
# --------------------------------------------------

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(random_forest_model, MODEL_PATH)

print("\nRandom Forest model saved successfully!")
print("Saved location:", MODEL_PATH)


# --------------------------------------------------
# 11. MODEL EVALUATION
# --------------------------------------------------

models = {
    "Logistic Regression": y_pred_logistic,
    "Decision Tree": y_pred_tree,
    "Random Forest": y_pred_forest
}

results = []

for model_name, predictions in models.items():

    accuracy = accuracy_score(y_test, predictions)

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Macro F1-Score": macro_f1,
        "Weighted F1-Score": weighted_f1
    })

    print("\n", model_name)
    print("Accuracy:", accuracy)
    print("Macro F1-Score:", macro_f1)
    print("Weighted F1-Score:", weighted_f1)

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))


# --------------------------------------------------
# 12. MODEL PERFORMANCE COMPARISON
# --------------------------------------------------

model_comparison = pd.DataFrame(results)

print("\nMODEL PERFORMANCE COMPARISON")
print(model_comparison.round(3).to_string(index=False))


# --------------------------------------------------
# 13. ROC-AUC EVALUATION
# --------------------------------------------------

print("\nMULTICLASS ROC-AUC SCORES")

for model_name, model in [
    ("Logistic Regression", logistic_model),
    ("Decision Tree", decision_tree_model),
    ("Random Forest", random_forest_model)
]:

    probabilities = model.predict_proba(X_test)

    roc_auc = roc_auc_score(
        y_test,
        probabilities,
        multi_class="ovr",
        average="macro",
        labels=model.classes_
    )

    print(model_name, "ROC-AUC:", roc_auc)


# --------------------------------------------------
# 14. COMPLETION MESSAGE
# --------------------------------------------------

print("\nModel building and evaluation completed!")
