from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd

import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, classification_report, r2_score, mean_absolute_error


def _encode_features(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for col in X.columns:
        if X[col].dtype == "object" or str(X[col].dtype).startswith("category"):
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
    return X


def _infer_task(y: pd.Series) -> str:
    # Heuristic: object/categorical => classification
    if y.dtype == "object" or str(y.dtype).startswith("category"):
        return "classification"
    # If numeric but few unique values, still classification
    nunique = y.nunique(dropna=True)
    if nunique <= 20:
        return "classification"
    return "regression"


def train_random_forest(df: pd.DataFrame, target_col: str, test_size: float = 0.2, n_estimators: int = 200) -> Dict[str, Any]:
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found.")

    X = df.drop(columns=[target_col])
    y = df[target_col]

    X = _encode_features(X)

    task = _infer_task(y)

    # If classification & y is non-numeric, encode y too
    y_enc = y
    y_label_encoder = None
    if task == "classification" and (y.dtype == "object" or str(y.dtype).startswith("category")):
        y_label_encoder = LabelEncoder()
        y_enc = y_label_encoder.fit_transform(y.astype(str))

    X_train, X_test, y_train, y_test = train_test_split(X, y_enc, test_size=test_size, random_state=42)

    if task == "classification":
        model = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        acc = accuracy_score(y_test, preds)
        report = classification_report(y_test, preds)

        metrics = {"task": task, "accuracy": float(acc)}

    else:
        model = RandomForestRegressor(n_estimators=n_estimators, random_state=42)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        r2 = r2_score(y_test, preds)
        mae = mean_absolute_error(y_test, preds)

        metrics = {"task": task, "r2": float(r2), "mae": float(mae)}
        report = f"R2: {r2:.4f}\nMAE: {mae:.4f}"

    # Feature importances
    importances = getattr(model, "feature_importances_", None)
    artifacts = []
    if importances is not None:
        fi = pd.DataFrame({"feature": X.columns, "importance": importances}).sort_values("importance", ascending=False)
        fig = px.bar(fi.head(20), x="feature", y="importance")
        artifacts.append({"type": "dataframe", "title": "Feature importance table", "value": fi})
        artifacts.append({"type": "plotly", "title": "Top feature importances", "value": fig})

    return {"metrics": metrics, "report": report, "artifacts": artifacts}


# ---- Tool wrapper ----
def tool_train_model(df: pd.DataFrame, target_col: str, test_size: float = 0.2, n_estimators: int = 200) -> Dict[str, Any]:
    out = train_random_forest(df, target_col=target_col, test_size=test_size, n_estimators=n_estimators)

    metrics = out["metrics"]
    report = out["report"]
    artifacts = out["artifacts"]

    artifacts = [{"type": "text", "title": "Model report", "value": report}] + artifacts

    return {
        "df": df,
        "message": f"Trained RandomForest ({metrics.get('task')}) with target='{target_col}', test_size={test_size}, n_estimators={n_estimators}.",
        "metrics": metrics,
        "artifacts": artifacts,
    }
