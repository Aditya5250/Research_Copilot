import streamlit as st


def render_final_report(
    topic: str,
    report: str,
    critique_score: int | None = None,
    iteration: int | None = None,
) -> None:
    """Render the final cited research report with quality metrics and download option."""
    st.divider()
    st.subheader("Final Research Report")

    col1, col2 = st.columns(2)
    if critique_score is not None:
        col1.metric("Critic Quality Score", f"{critique_score} / 10")
    if iteration is not None:
        col2.metric("Research Iterations", str(iteration))

    st.markdown(report)

    st.download_button(
        label="Download Report (.md)",
        data=report,
        file_name=f"{topic[:40].strip().replace(' ', '_').lower()}_report.md",
        mime="text/markdown",
    )