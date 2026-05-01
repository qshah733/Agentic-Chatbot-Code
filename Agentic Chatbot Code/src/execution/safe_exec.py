from typing import Dict, Any
import io
import contextlib

import pandas as pd
import numpy as np
import plotly.express as px
import matplotlib.pyplot as plt
import seaborn as sns

from src.config.settings import BLOCKED_CODE_PATTERNS
from src.execution.error_utils import format_exception


def _basic_block(code: str) -> None:
    lower = (code or "").lower()
    for pat in BLOCKED_CODE_PATTERNS:
        if pat in lower:
            raise ValueError(f"Blocked code pattern detected: '{pat}'")


def run_python_code(code: str, df: pd.DataFrame) -> Dict[str, Any]:
    """
    Executes LLM-generated python code in a restricted environment.
    Expected to set OUTPUT dict, e.g.:
      OUTPUT = {"message":"...", "table": df.head(), "fig": fig, "df": df}

    NOTE: This is not perfect sandboxing; it's a pragmatic demo runner.
    """
    try:
        _basic_block(code)

        safe_builtins = {
            "print": print,
            "len": len,
            "range": range,
            "min": min,
            "max": max,
            "sum": sum,
            "abs": abs,
            "round": round,
            "sorted": sorted,
            "enumerate": enumerate,
            "zip": zip,
            "list": list,
            "dict": dict,
            "set": set,
            "tuple": tuple,
            "float": float,
            "int": int,
            "str": str,
            "bool": bool,
        }

        env = {
            "__builtins__": safe_builtins,
            "pd": pd,
            "np": np,
            "px": px,
            "plt": plt,
            "sns": sns,
            "df": df.copy(),
        }

        locals_ = {}

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(code, env, locals_)

        stdout = buf.getvalue()

        output = locals_.get("OUTPUT") or env.get("OUTPUT")
        if output is None:
            output = {"message": "Code ran but OUTPUT was not defined.", "artifacts": []}

        # Normalize artifacts (optional)
        artifacts = []

        # If user puts table/fig in OUTPUT, convert to artifacts list
        if "table" in output and output["table"] is not None:
            artifacts.append({"type": "dataframe", "title": "Table", "value": output["table"]})
        if "fig" in output and output["fig"] is not None:
            # assume plotly or matplotlib; caller can display based on object type
            fig_obj = output["fig"]
            ftype = "plotly"
            try:
                import plotly.graph_objects as go  # noqa
                if hasattr(fig_obj, "to_plotly_json"):
                    ftype = "plotly"
                else:
                    ftype = "matplotlib"
            except Exception:
                pass
            artifacts.append({"type": ftype, "title": "Figure", "value": fig_obj})

        # If OUTPUT already provides artifacts, append them too
        if isinstance(output.get("artifacts"), list):
            artifacts.extend(output["artifacts"])

        normalized_output = {
            "message": output.get("message", ""),
            "metrics": output.get("metrics", {}),
            "df": output.get("df", df),
            "artifacts": artifacts,
            "stdout": stdout,
        }

        return {"ok": True, "output": normalized_output, "error": ""}

    except Exception as e:
        return {"ok": False, "output": {}, "error": format_exception(e)}
