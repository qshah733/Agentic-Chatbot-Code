from src.tools.registry import Tool, register_tool

from src.tools.data_tools import tool_clean_data, tool_describe, tool_overview
from src.tools.viz_tools import tool_plot, tool_corr_heatmap
from src.tools.ml_tools import tool_train_model


def register_all_tools() -> None:
    """
    Call once at app startup.
    This is the MCP-like tool registration.
    """
    register_tool(
        Tool(
            name="overview",
            description="Get dataset overview (dtype, missing values, unique counts) and preview rows.",
            args_schema={},
            func=tool_overview,
        )
    )

    register_tool(
        Tool(
            name="clean_data",
            description="Clean dataset: fill missing values; optionally remove duplicates and convert dtypes.",
            args_schema={
                "remove_duplicates": "bool",
                "convert_dtypes": "bool",
            },
            func=tool_clean_data,
        )
    )

    register_tool(
        Tool(
            name="describe",
            description="Compute descriptive statistics (pandas describe(include='all')).",
            args_schema={},
            func=tool_describe,
        )
    )

    register_tool(
        Tool(
            name="plot",
            description="Create a plotly chart. plot_type in: line, bar, histogram, box, scatter, heatmap, pie, 3d_scatter.",
            args_schema={
                "plot_type": "str",
                "x": "str",
                "y": "str",
                "z": "str",
                "category": "str",
            },
            func=tool_plot,
        )
    )

    register_tool(
        Tool(
            name="correlation_heatmap",
            description="Create a matplotlib/seaborn correlation heatmap for numeric columns.",
            args_schema={},
            func=tool_corr_heatmap,
        )
    )

    register_tool(
        Tool(
            name="train_model",
            description="Train a RandomForest model (classification or regression inferred) and return metrics + report.",
            args_schema={
                "target_col": "str",
                "test_size": "float",
                "n_estimators": "int",
            },
            func=tool_train_model,
        )
    )
