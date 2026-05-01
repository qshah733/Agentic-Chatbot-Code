import streamlit as st
from typing import Dict, Any
import pandas as pd

from src.agent.orchestrator import run_agent_turn


def _render_artifacts(artifacts):
    for a in artifacts or []:
        atype = a.get("type")
        title = a.get("title", "Artifact")
        value = a.get("value")

        if atype == "dataframe":
            st.write(f"**{title}**")
            st.dataframe(value, use_container_width=True)

        elif atype == "plotly":
            st.write(f"**{title}**")
            st.plotly_chart(value, use_container_width=True)

        elif atype == "matplotlib":
            st.write(f"**{title}**")
            st.pyplot(value)

        elif atype == "text":
            st.write(f"**{title}**")
            st.code(value)

        else:
            st.write(f"**{title}**")
            st.write(value)


def render_chat_tab(df: pd.DataFrame, memory: Dict[str, Any]) -> Dict[str, Any]:
    st.subheader("Agentic Chatbot (Gemini)")

    # Show existing chat
    for m in memory.get("chat_history", []):
        role = m.get("role", "assistant")
        content = m.get("content", "")
        with st.chat_message(role):
            st.write(content)

    user_msg = st.chat_input("Ask me to analyze your dataset (e.g., 'clean data', 'describe', 'plot scatter', 'train model')")

    if user_msg:
        with st.chat_message("user"):
            st.write(user_msg)

        with st.chat_message("assistant"):
            with st.spinner("Thinking (planning + tool execution)..."):
                out = run_agent_turn(user_msg, df, memory)

            st.write(out.get("assistant_message", ""))

            # show metrics if any
            metrics = out.get("metrics", {})
            if metrics:
                st.write("**Metrics**")
                st.json(metrics)

            # artifacts
            _render_artifacts(out.get("artifacts", []))

            # debug view (for supervisor demo)
            with st.expander("Debug (Agent plan / tool selection / errors)"):
                st.json(out.get("debug", {}))

        return out

    return {}
