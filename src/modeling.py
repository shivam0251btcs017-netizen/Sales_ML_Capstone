import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, r2_score, mean_squared_error, mean_absolute_error)
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.base import clone

RANDOM_STATE = 42

def build_preprocessor(X):
    numeric = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),
                             ("scaler", StandardScaler())])
    categorical_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                 ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", numeric_pipe, numeric),
                              ("cat", categorical_pipe, categorical)])

def build_pipeline(X, estimator):
    return Pipeline([("prep", build_preprocessor(X)), ("model", estimator)])

def train_classifiers(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE,
                                                class_weight="balanced_subsample", n_jobs=-1),
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "Naive Bayes": GaussianNB()
    }
    results, fitted = [], {}
    for name, estimator in candidates.items():
        model = build_pipeline(X_train, estimator)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
        results.append({
            "Model": name, "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1": f1_score(y_test, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, proba) if proba is not None and y_test.nunique() == 2 else np.nan
        })
        fitted[name] = model
    table = pd.DataFrame(results).sort_values("F1", ascending=False)
    return table, fitted, (X_train, X_test, y_train, y_test)

def train_regressors(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE)
    candidates = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
        "KNN": KNeighborsRegressor(n_neighbors=7)
    }
    results, fitted = [], {}
    for name, estimator in candidates.items():
        model = build_pipeline(X_train, estimator)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        rmse = mean_squared_error(y_test, pred) ** 0.5
        results.append({"Model": name, "R²": r2_score(y_test, pred),
                        "RMSE": rmse, "MAE": mean_absolute_error(y_test, pred)})
        fitted[name] = model
    table = pd.DataFrame(results).sort_values("R²", ascending=False)
    return table, fitted, (X_train, X_test, y_train, y_test)

def tune_random_forest_classifier(X_train, y_train):
    pipe = build_pipeline(X_train, RandomForestClassifier(
        random_state=RANDOM_STATE, class_weight="balanced_subsample", n_jobs=-1))
    grid = GridSearchCV(pipe, {"model__n_estimators": [100, 200],
                               "model__max_depth": [None, 8, 14]},
                        scoring="f1", cv=3, n_jobs=-1)
    grid.fit(X_train, y_train)
    return grid

def tune_random_forest_regressor(X_train, y_train):
    pipe = build_pipeline(X_train, RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1))
    grid = GridSearchCV(pipe, {"model__n_estimators": [100, 200],
                               "model__max_depth": [None, 8, 14]},
                        scoring="r2", cv=3, n_jobs=-1)
    grid.fit(X_train, y_train)
    return grid
