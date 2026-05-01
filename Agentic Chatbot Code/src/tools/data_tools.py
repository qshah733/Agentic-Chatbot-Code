from typing import Dict, Any
import pandas as pd
import numpy as np


def clean_data(df: pd.DataFrame, remove_duplicates: bool = False, convert_dtypes: bool = False) -> pd.DataFrame:
    df = df.copy()

    # Fill missing
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            mean_val = df[col].mean()
            df[col] = df[col].fillna(mean_val)
        else:
            mode_val = df[col].mode().iloc[0] if not df[col].mode().empty else ""
            df[col] = df[col].fillna(mode_val)

    if remove_duplicates:
        df = df.drop_duplicates(keep="first")

    if convert_dtypes:
        for col in df.columns:
            if df[col].dtype == "object":
                try:
                    df[col] = pd.to_numeric(df[col], errors="raise")
                except Exception:
                    try:
                        df[col] = pd.to_datetime(df[col], errors="raise")
                    except Exception:
                        pass
    return df


def dataset_overview(df: pd.DataFrame) -> pd.DataFrame:
    ov = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "missing_%": (df.isna().mean() * 100).round(2),
        "unique": df.nunique(dropna=False),
    })
    return ov.sort_values(by=["missing", "unique"], ascending=False)


# ---- Tool wrappers (return dict with df/message/artifacts/metrics) ----

def tool_clean_data(df: pd.DataFrame, remove_duplicates: bool = False, convert_dtypes: bool = False) -> Dict[str, Any]:
    before = df.shape
    out_df = clean_data(df, remove_duplicates=remove_duplicates, convert_dtypes=convert_dtypes)
    after = out_df.shape

    ov = dataset_overview(out_df)

    return {
        "df": out_df,
        "message": f"Cleaned dataset. Shape {before} → {after}. remove_duplicates={remove_duplicates}, convert_dtypes={convert_dtypes}",
        "metrics": {},
        "artifacts": [
            {"type": "dataframe", "title": "Dataset overview after cleaning", "value": ov},
            {"type": "dataframe", "title": "First 5 rows (after cleaning)", "value": out_df.head(5)},
        ],
    }


def tool_describe(df: pd.DataFrame) -> Dict[str, Any]:
    desc = df.describe(include="all")
    return {
        "df": df,
        "message": "Computed descriptive statistics using pandas describe(include='all').",
        "metrics": {},
        "artifacts": [
            {"type": "dataframe", "title": "Descriptive statistics", "value": desc},
        ],
    }


def tool_overview(df: pd.DataFrame) -> Dict[str, Any]:
    ov = dataset_overview(df)
    return {
        "df": df,
        "message": "Generated dataset overview (dtype, missing values, unique counts).",
        "metrics": {},
        "artifacts": [
            {"type": "dataframe", "title": "Dataset overview", "value": ov},
            {"type": "dataframe", "title": "First 10 rows", "value": df.head(10)},
        ],
    }
