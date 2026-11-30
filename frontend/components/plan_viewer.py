import streamlit as st


def render_plan_approval(plan: list[str]) -> tuple[bool, list[str]]:
    """Render an editable research plan and return (approved, edited_plan)."""
    st.subheader("Review & Approve Research Plan")
    st.info("The workflow is paused before research. Edit the sub-questions below if needed.")

    edited_text = st.text_area(
        "Research Sub-Questions (one per line)",
        value="\n".join(plan),
        height=160,
        key="hitl_plan_editor",
    )

    edited_plan = [line.strip() for line in edited_text.splitlines() if line.strip()]
    approved = st.button("Approve & Continue Research", type="primary", use_container_width=True)
    return approved, edited_plan