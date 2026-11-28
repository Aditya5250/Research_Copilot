from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from copilot.rag.ingest import extract_pdf_chunks, split_text_with_overlap
from copilot.rag.retriever import RetrievedChunk
from copilot.tools.rag_search import rag_search_tool


def test_split_text_with_overlap_creates_overlapping_chunks() -> None:
    text = " ".join(f"word{i}" for i in range(120))
    chunks = split_text_with_overlap(text, chunk_size=100, chunk_overlap=20)

    assert len(chunks) > 1
    assert all(len(c) <= 100 for c in chunks)


def test_extract_pdf_chunks_preserves_page_numbers() -> None:
    mock_page_1 = MagicMock()
    mock_page_1.extract_text.return_value = "India EV battery policy overview."
    mock_page_2 = MagicMock()
    mock_page_2.extract_text.return_value = "China LFP cell manufacturing scale."

    mock_reader = MagicMock()
    mock_reader.pages = [mock_page_1, mock_page_2]

    with patch("copilot.rag.ingest.PdfReader", return_value=mock_reader):
        total_pages, chunks = extract_pdf_chunks(b"%PDF-mock")

    assert total_pages == 2
    assert len(chunks) == 2
    assert chunks[0].page_number == 1
    assert chunks[1].page_number == 2


@pytest.mark.asyncio
async def test_rag_search_tool_formats_citations() -> None:
    mock_chunks = [
        RetrievedChunk(
            filename="ev_report.pdf",
            page_number=4,
            content="China accounts for over 70% of global battery cell production.",
            similarity=0.89,
        )
    ]

    with patch(
        "copilot.tools.rag_search.retrieve_similar_chunks",
        new=AsyncMock(return_value=mock_chunks),
    ):
        output = await rag_search_tool.ainvoke({"query": "China battery share"})

    assert "ev_report.pdf" in output
    assert "Page 4" in output
    assert "70%" in output