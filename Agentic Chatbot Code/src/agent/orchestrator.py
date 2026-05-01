import json
from typing import Dict, Any, Optional, List, Tuple

import pandas as pd

from src.llm.gemini_client import llm_generate
from src.llm.prompts import build_action_prompt, build_fix_prompt, build_final_response_prompt
from src.agent.memory import add_message, add_decision, recent_messages
from src.tools.registry import list_tool_specs, call_tool
from src.execution.safe_exec import run_python_code


def _dataset_schema(df: pd.DataFrame) -> Dict[str, Any]:
    return {
        "shape": list(df.shape),
        "columns": list(df.columns),
        "dtypes": {c: str(df[c].dtype) for c in df.columns},
        "missing": {c: int(df[c].isna().sum()) for c in df.columns},
        "head_preview": df.head(3).to_dict(orient="records"),
    }


def _extract_json(text: str) -> Dict[str, Any]:
    """
    Robust-ish JSON extraction when model adds extra text.
    """
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in LLM output.")
    return json.loads(text[start:end + 1])


def _summarize_tool_output(tool_output: Dict[str, Any]) -> str:
    """
    Build a short summary string to pass to LLM for final response.
    """
    parts = []
    msg = tool_output.get("message")
    if msg:
        parts.append(f"Message: {msg}")

    metrics = tool_output.get("metrics", {})
    if metrics:
        parts.append(f"Metrics: {metrics}")

    # If artifacts include tables, summarize shapes
    artifacts = tool_output.get("artifacts", [])
    if artifacts:
        artifact_summaries = []
        for a in artifacts:
            atype = a.get("type")
            title = a.get("title", "")
            val = a.get("value")
            if atype == "dataframe" and hasattr(val, "shape"):
                artifact_summaries.append(f"{title} (table shape={val.shape})")
            elif atype in ("plotly", "matplotlib"):
                artifact_summaries.append(f"{title} ({atype} figure)")
            elif atype == "text":
                artifact_summaries.append(f"{title} (text)")
        if artifact_summaries:
            parts.append("Artifacts: " + "; ".join(artifact_summaries))

    return "\n".join(parts) if parts else "No result summary available."


def run_agent_turn(user_query: str, df: pd.DataFrame, memory: Dict[str, Any]) -> Dict[str, Any]:
    """
    One agent turn:
      - Plan (LLM)
      - Execute tool or code
      - Fix if error
      - Final response (LLM)
    Returns:
      {
        "df": updated_df,
        "assistant_message": "...",
        "artifacts": [...],
        "debug": {...}
      }
    """
    add_message(memory, "user", user_query)

    schema = _dataset_schema(df)
    tools = list_tool_specs()
    msgs = recent_messages(memory, n=10)

    # 1) Decide action
    action_prompt = build_action_prompt(
        user_query=user_query,
        dataset_schema=schema,
        tool_specs=tools,
        recent_messages=msgs,
    )
    raw_action = llm_generate(action_prompt, temperature=0.2)
    debug = {"raw_action": raw_action}

    # 2) Parse and execute with fix loop
    last_error: Optional[str] = None
    action: Optional[Dict[str, Any]] = None
    tool_output: Optional[Dict[str, Any]] = None
    updated_df = df

    for attempt in range(3):  # initial + 2 fixes
        try:
            action = _extract_json(raw_action)
            debug["action_json"] = action

            if action.get("needs_user_input") is True:
                question = action.get("question_for_user") or "Can you clarify your request?"
                add_message(memory, "assistant", question)
                return {
                    "df": updated_df,
                    "assistant_message": question,
                    "artifacts": [],
                    "debug": debug,
                }

            action_type = action.get("action_type", "tool")

            if action_type == "tool":
                tool_name = action.get("tool_name", "")
                tool_args = action.get("tool_args", {}) or {}
                add_decision(memory, {"tool": tool_name, "args": tool_args})

                tool_output = call_tool(tool_name, df=updated_df, **tool_args)
                # tool may return updated df
                if tool_output.get("df") is not None:
                    updated_df = tool_output["df"]

            elif action_type == "code":
                code = action.get("python_code", "")
                add_decision(memory, {"code": code[:500]})
                exec_out = run_python_code(code=code, df=updated_df)

                if not exec_out["ok"]:
                    raise RuntimeError(exec_out["error"] or "Code execution failed.")

                tool_output = {
                    "message": exec_out["output"].get("message", "Code executed."),
                    "df": exec_out["output"].get("df", updated_df),
                    "metrics": exec_out["output"].get("metrics", {}),
                    "artifacts": exec_out["output"].get("artifacts", []),
                }
                if tool_output.get("df") is not None:
                    updated_df = tool_output["df"]

            else:
                raise ValueError(f"Unknown action_type: {action_type}")

            # If we reached here, success
            last_error = None
            break

        except Exception as e:
            last_error = str(e)
            debug.setdefault("errors", []).append(last_error)

            bad_json = raw_action
            fix_prompt = build_fix_prompt(bad_json=bad_json, error=last_error)
            raw_action = llm_generate(fix_prompt, temperature=0.2)

    if last_error is not None or tool_output is None:
        msg = f"I couldn't complete that due to an error: {last_error}"
        add_message(memory, "assistant", msg)
        return {"df": updated_df, "assistant_message": msg, "artifacts": [], "debug": debug}

    # 3) Final response using results
    summary = _summarize_tool_output(tool_output)
    debug["tool_result_summary"] = summary

    final_prompt = build_final_response_prompt(
        user_query=user_query,
        action_json=action or {},
        tool_result_summary=summary,
        recent_messages=msgs,
    )
    assistant_message = llm_generate(final_prompt, temperature=0.2)

    add_message(memory, "assistant", assistant_message)

    return {
        "df": updated_df,
        "assistant_message": assistant_message,
        "artifacts": tool_output.get("artifacts", []),
        "debug": debug,
        "tool_output_message": tool_output.get("message", ""),
        "metrics": tool_output.get("metrics", {}),
    }
