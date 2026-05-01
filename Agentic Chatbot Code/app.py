import streamlit as st
import pandas as pd

from src.tools import register_all_tools
from src.agent.memory import new_memory
from src.ui.dashboard_ui import render_dashboard_tab
from src.ui.chat_ui import render_chat_tab
from src.config.settings import GEMINI_API_KEY


st.set_page_config(page_title="Agentic Data Science Assistant", layout="wide")

# Register tools once (MCP-style registry)
register_all_tools()

st.title("Agentic Data Science Assistant (Gemini + Streamlit)")
st.caption("Dashboard + Chatbot | Agent loop: Plan → Tool/Code → Execute → Fix → Respond")

# ---- Session state init ----
if "df" not in st.session_state:
    st.session_state.df = None
if "memory" not in st.session_state:
    st.session_state.memory = new_memory()
if "filename" not in st.session_state:
    st.session_state.filename = None

# ---- Sidebar: Dataset upload + session controls ----
with st.sidebar:
    st.header("Dataset")

    uploaded = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
            st.session_state.df = df
            st.session_state.filename = uploaded.name
            st.success(f"Loaded: {uploaded.name}")
        except Exception as e:
            st.session_state.df = None
            st.session_state.filename = None
            st.error(f"Failed to load CSV: {e}")

    if st.session_state.df is not None:
        st.write("Shape:", st.session_state.df.shape)

    st.divider()

    if st.button("Reset Chat Memory"):
        st.session_state.memory = new_memory()
        st.toast("Chat memory reset.")

    if st.button("Reset Everything"):
        st.session_state.df = None
        st.session_state.filename = None
        st.session_state.memory = new_memory()
        st.toast("Session reset.")

# ---- API key check ----
if not GEMINI_API_KEY:
    st.warning("GEMINI_API_KEY not found. Add it to your .env file to enable the Agentic Chatbot.")

# ---- Main tabs ----
tab1, tab2, tab3 = st.tabs(["📊 Dashboard", "💬 Agentic Chatbot", "ℹ️ About"])

with tab1:
    if st.session_state.df is None:
        st.info("Upload a CSV file from the sidebar to use the dashboard.")
    else:
        render_dashboard_tab(st.session_state.df)

with tab2:
    if st.session_state.df is None:
        st.info("Upload a CSV file from the sidebar to chat with the agent.")
    elif not GEMINI_API_KEY:
        st.info("Add GEMINI_API_KEY in .env to enable chat.")
    else:
        out = render_chat_tab(st.session_state.df, st.session_state.memory)
        # Agent may update df (e.g., cleaning). Keep it in session state.
        if out and isinstance(out, dict) and out.get("df") is not None:
            st.session_state.df = out["df"]

with tab3:
    st.subheader("What this project demonstrates")
    st.markdown(
        """
- **Agentic AI**: Planner → Tool selection → Execution → Auto-fix → Final explanation  
- **MCP-like tools**: Tool registry + dispatcher (structured tool calling)  
- **LLM**: Gemini used for decisions + explanations  
- **Practical workflow**: end-to-end data analysis with unseen datasets  
        """
    )
