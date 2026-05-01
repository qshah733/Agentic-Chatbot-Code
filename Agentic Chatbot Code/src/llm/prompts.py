from typing import List, Dict, Any


def _format_messages(messages: List[Dict[str, str]]) -> str:
    if not messages:
        return "No prior messages."
    lines = []
    for m in messages[-10:]:
        role = m.get("role", "unknown")
        content = m.get("content", "")
        lines.append(f"{role.upper()}: {content}")
    return "\n".join(lines)


def build_action_prompt(
    user_query: str,
    dataset_schema: Dict[str, Any],
    tool_specs: List[Dict[str, Any]],
    recent_messages: List[Dict[str, str]],
) -> str:
    """
    Ask LLM to return a structured action:
      - tool call OR python code
    """
    return f"""
You are an Agentic Data Science Assistant.

You must help the user analyze a CSV dataset using available tools or (if necessary) short python code.
You must NOT invent columns. Use the dataset schema.

DATASET_SCHEMA:
{dataset_schema}

AVAILABLE_TOOLS (MCP-style tool registry):
{tool_specs}

RECENT_CONVERSATION:
{_format_messages(recent_messages)}

USER_REQUEST:
{user_query}

Return ONLY valid JSON with this exact structure (no markdown, no extra text):

{{
  "action_type": "tool" | "code",
  "tool_name": "<one tool name from AVAILABLE_TOOLS, if action_type=tool>",
  "tool_args": {{ }},
  "python_code": "<python code, if action_type=code>",
  "short_plan": ["step 1", "step 2"],
  "needs_user_input": false,
  "question_for_user": ""
}}

Rules:
- Prefer action_type="tool" whenever possible.
- If user request is ambiguous (missing columns, unclear target), set needs_user_input=true and ask ONE clear question.
- If using python_code:
  - Assume variables available: df, pd, np, px, plt, sns
  - Put final result in a dict named OUTPUT
    Example: OUTPUT = {{"message":"...", "table": some_dataframe, "fig": fig, "df": df}}
""".strip()


def build_fix_prompt(bad_json: str, error: str) -> str:
    return f"""
The previous agent action failed.

BAD_ACTION_JSON:
{bad_json}

ERROR:
{error}

Return ONLY corrected JSON with the same structure as before.
No markdown, no explanation.
""".strip()


def build_final_response_prompt(
    user_query: str,
    action_json: Dict[str, Any],
    tool_result_summary: str,
    recent_messages: List[Dict[str, str]],
) -> str:
    """
    Generate final user-facing response after execution.
    """
    return f"""
You are an Agentic Data Science Assistant.
Write a clear, helpful response to the user.

RECENT_CONVERSATION:
{_format_messages(recent_messages)}

USER_REQUEST:
{user_query}

ACTION_TAKEN (JSON):
{action_json}

RESULT_SUMMARY:
{tool_result_summary}

Write:
1) What you did (brief)
2) Key results (numbers if present)
3) What the user can do next (1-3 suggestions)

Do NOT mention internal prompts. Do NOT output JSON. Plain text only.
""".strip()
