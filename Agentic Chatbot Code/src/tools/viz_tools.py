from typing import Dict, Any, Optional
import numpy as np
import pandas as pd
import plotly.express as px
import matplotlib.pyplot as plt
import seaborn as sns


def _normalize_plot_type(plot_type: str) -> str:
    pt = (plot_type or "").strip().lower()
    mapping = {
        "line": "line",
        "line plot": "line",
        "bar": "bar",
        "bar chart": "bar",
        "hist": "histogram",
        "histogram": "histogram",
        "box": "box",
        "box plot": "box",
        "scatter": "scatter",
        "scatter plot": "scatter",
        "heatmap": "heatmap",
        "pie": "pie",
        "pie chart": "pie",
        "3d": "3d_scatter",
        "3d plot": "3d_scatter",
        "3d scatter": "3d_scatter",
    }
    return mapping.get(pt, pt)


def plot_chart(
    df: pd.DataFrame,
    plot_type: str,
    x: Optional[str] = None,
    y: Optional[str] = None,
    z: Optional[str] = None,
    category: Optional[str] = None,
):
    pt = _normalize_plot_type(plot_type)

    if pt == "line":
        if not x or not y:
            raise ValueError("Line plot requires x and y.")
        return px.line(df, x=x, y=y)

    if pt == "bar":
        if not x:
            raise ValueError("Bar chart requires x.")
        return px.bar(df, x=x)

    if pt == "histogram":
        if not x:
            raise ValueError("Histogram requires x.")
        return px.histogram(df, x=x)

    if pt == "box":
        if not y:
            raise ValueError("Box plot requires y.")
        return px.box(df, y=y)

    if pt == "scatter":
        if not x or not y:
            raise ValueError("Scatter plot requires x and y.")
        return px.scatter(df, x=x, y=y)

    if pt == "heatmap":
        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
        if len(numeric_cols) < 2:
            raise ValueError("Not enough numeric columns for correlation heatmap.")
        corr = df[numeric_cols].corr()
        return px.imshow(corr)

    if pt == "pie":
        if not category:
            raise ValueError("Pie chart requires category column.")
        return px.pie(df, names=category)

    if pt == "3d_scatter":
        if not x or not y or not z:
            raise ValueError("3D scatter requires x, y, z.")
        return px.scatter_3d(df, x=x, y=y, z=z)

    raise ValueError(f"Unsupported plot_type: {plot_type}")


def correlation_heatmap_matplotlib(df: pd.DataFrame):
    numeric = df.select_dtypes(include=[np.number])
    if numeric.shape[1] < 2:
        raise ValueError("Not enough numeric columns for correlation heatmap.")
    fig, ax = plt.subplots()
    sns.heatmap(numeric.corr(), annot=True, cmap="coolwarm", ax=ax)
    return fig


# ---- Tool wrappers ----

def tool_plot(df: pd.DataFrame, plot_type: str, x: str = None, y: str = None, z: str = None, category: str = None) -> Dict[str, Any]:
    fig = plot_chart(df, plot_type=plot_type, x=x, y=y, z=z, category=category)
    title = f"{plot_type} chart"
    return {
        "df": df,
        "message": f"Created {plot_type} visualization.",
        "metrics": {},
        "artifacts": [
            {"type": "plotly", "title": title, "value": fig},
        ],
    }


def tool_corr_heatmap(df: pd.DataFrame) -> Dict[str, Any]:
    fig = correlation_heatmap_matplotlib(df)
    return {
        "df": df,
        "message": "Generated correlation heatmap (numeric columns).",
        "metrics": {},
        "artifacts": [
            {"type": "matplotlib", "title": "Correlation heatmap", "value": fig},
        ],
    }
