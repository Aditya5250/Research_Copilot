import os
import sys
from pathlib import Path

import httpx
import streamlit as st

_ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from frontend.components.plan_viewer import render_plan_approval
from frontend.components.progress_stream import stream_sse_events
from frontend.components.report_renderer import render_final_report

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000/api")

st.set_page_config(page_title="AI Research Copilot", page_icon="🔬", layout="wide")
st.title("AI Research Copilot")
st.caption("Multi-Agent Research Platform (LangGraph + pgvector + FastAPI)")

# Initialize Streamlit session state
for key, default in {
    "thread_id": None,
    "topic": "",
    "plan": [],
    "awaiting_approval": False,
    "final_state": None,
    "logs": [],
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# Sidebar: Document Upload & Settings
with st.sidebar:
    st.header("Knowledge Base (PDF RAG)")
    uploaded_file = st.file_uploader("Upload PDF for RAG", type=["pdf"])
    if uploaded_file is not None and st.button("Index PDF"):
        with st.spinner("Ingesting and embedding PDF..."):
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
            try:
                resp = httpx.post(f"{API_BASE_URL}/documents/upload", files=files, timeout=180.0)
                if resp.status_code == 200:
                    data = resp.json()
                    st.success(f"Indexed {data['filename']} ({data['total_pages']} pages)")
                elif "<!doctype html>" in resp.text.lower() or resp.status_code in {502, 504}:
                    st.error(
                        f"Upload failed (HTTP {resp.status_code}): Server timed out or exceeded "
                        "free-tier memory (512 MB). Try a smaller PDF or split large books into chapters."
                    )
                else:
                    try:
                        detail = resp.json().get("detail", resp.text)
                    except ValueError:
                        detail = resp.text
                    st.error(f"Upload failed: {detail}")
            except httpx.HTTPError as exc:
                st.error(f"Upload request failed: {exc}")

    st.divider()
    st.header("Research Settings")
    enable_web = st.checkbox("Enable Web Search (Tavily)", value=True)
    enable_rag = st.checkbox("Enable Document RAG", value=True)
    max_loops = st.slider("Max Critic Revision Loops", min_value=1, max_value=5, value=3)

# Main Query Form
topic_input = st.text_input(
    "Enter a research topic",
    placeholder="e.g., Compare the EV battery market in India vs. China",
)

if st.button("Start Research", type="primary", disabled=not topic_input.strip()):
    st.session_state.topic = topic_input.strip()
    st.session_state.final_state = None
    st.session_state.awaiting_approval = False
    st.session_state.logs = []

    with st.status("Planning research...", expanded=True) as status_box:
        for event, data in stream_sse_events(
            f"{API_BASE_URL}/research/stream",
            payload={
                "topic": st.session_state.topic,
                "max_loops": max_loops,
                "enable_web": enable_web,
                "enable_rag": enable_rag,
            },
        ):
            if event == "started":
                st.session_state.thread_id = data["thread_id"]
                st.write(f"Started thread `{data['thread_id']}`")
            elif event == "node_update":
                msg = f"Completed node: **{data['node']}**"
                st.session_state.logs.append(msg)
                st.write(msg)
            elif event == "paused_for_approval":
                st.session_state.plan = data.get("plan", [])
                st.session_state.awaiting_approval = True
                status_box.update(label="Paused for Human Approval", state="complete")
            elif event == "error":
                st.error(data.get("detail", "Unknown error"))
                status_box.update(label="Failed", state="error")

# HITL Plan Approval Section
if st.session_state.awaiting_approval and st.session_state.thread_id:
    approved, edited_plan = render_plan_approval(st.session_state.plan)
    if approved:
        st.session_state.awaiting_approval = False
        with st.status("Running multi-agent research & critique...", expanded=True) as status_box:
            for event, data in stream_sse_events(
                f"{API_BASE_URL}/research/approve",
                payload={
                    "thread_id": st.session_state.thread_id,
                    "updated_plan": edited_plan,
                },
            ):
                if event == "node_update":
                    msg = f"Completed node: **{data['node']}**"
                    st.session_state.logs.append(msg)
                    st.write(msg)
                elif event == "completed":
                    st.session_state.final_state = data.get("state", {})
                    status_box.update(label="Research Complete", state="complete")
                elif event == "error":
                    st.error(data.get("detail", "Unknown error"))
                    status_box.update(label="Failed", state="error")

# Render Final Report
if st.session_state.final_state:
    state = st.session_state.final_state
    render_final_report(
        topic=st.session_state.topic,
        report=state.get("draft_report", ""),
        critique_score=state.get("critique_score"),
        iteration=state.get("iteration"),
    )