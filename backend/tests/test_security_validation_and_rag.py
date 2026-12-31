"""Focused tests for security, input validation, AI error handling, chunking, and RAG grounding."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from app.core.config import Settings
from app.core.rate_limit import SlidingWindowRateLimiter
from app.services.ocr_service import ocr_service
from app.services.sarvam_client import SarvamServiceClient
from app.utils.chunking import chunk_pages, clean_extracted_text, select_representative_chunks
from tests.test_api_and_isolation import make_sample_pdf_bytes, wait_for_paper_status


def test_production_rejects_default_jwt_secret():
    with pytest.raises(ValidationError, match="JWT_SECRET"):
        Settings(
            ENVIRONMENT="production",
            JWT_SECRET="dev-insecure-change-me-in-production-32bytes",
        )

    with pytest.raises(ValidationError, match="JWT_SECRET"):
        Settings(ENVIRONMENT="staging", JWT_SECRET="too-short")

    ok = Settings(
        ENVIRONMENT="production",
        JWT_SECRET="a-very-strong-random-production-secret-key-at-least-32-chars",
    )
    assert ok.ENVIRONMENT == "production"


def test_chunking_preserves_paragraphs_and_selects_representative_bounds():
    raw = "Abstract.\r\n\r\nFirst   paragraph with\tmetrics.\n\n\n\nSecond paragraph."
    cleaned = clean_extracted_text(raw)
    assert "\n\n" in cleaned
    assert "\t" not in cleaned

    long_para = "Sentence about Indic NLP benchmarks and multilingual evaluation. " * 25
    chunks = chunk_pages([(1, long_para), (2, "Concluding remarks and future work on OCR.")])
    assert len(chunks) >= 2
    assert chunks[-1].page_number == 2

    selected = select_representative_chunks(chunks, max_chars=400)
    assert "[Page 1]" in selected
    assert len(selected) <= 450


@pytest.mark.asyncio
async def test_rate_limiter_enforces_quota():
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=60)
    await limiter.check("client-1")
    await limiter.check("client-1")
    with pytest.raises(HTTPException) as exc_info:
        await limiter.check("client-1")
    assert exc_info.value.status_code == 429


def test_sarvam_client_missing_key_and_malformed_json(monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "your_sarvam_api_key_here")
    from app.core.config import get_settings

    get_settings.cache_clear()
    client = SarvamServiceClient()
    with pytest.raises(HTTPException) as exc_info:
        client._require_api_key()
    assert exc_info.value.status_code == 503

    with pytest.raises(HTTPException) as parse_exc:
        SarvamServiceClient.parse_json_response("not valid json at all")
    assert parse_exc.value.status_code == 502

    parsed = SarvamServiceClient.parse_json_response('```json\n{"answer": "ok"}\n```')
    assert parsed == {"answer": "ok"}

    monkeypatch.setenv("SARVAM_API_KEY", "test-sarvam-key")
    get_settings.cache_clear()


def test_ocr_pdf_slicer_caps_pages(tmp_path):
    pdf_bytes = make_sample_pdf_bytes(
        "Multi Page Paper",
        [f"Content for page {i} with sufficient length." for i in range(1, 6)],
    )
    src = tmp_path / "five_pages.pdf"
    src.write_bytes(pdf_bytes)

    sliced_path, page_limit, was_sliced = ocr_service._slice_pdf_if_needed(src, max_pages=2)
    try:
        assert was_sliced is True
        assert page_limit == 2
        assert sliced_path.exists()
    finally:
        if was_sliced:
            sliced_path.unlink(missing_ok=True)


@pytest.mark.asyncio
async def test_upload_validation_sort_guard_and_ai_failures(client, monkeypatch):
    reg = await client.post(
        "/api/auth/register",
        json={
            "email": "validation_tester@uni.edu",
            "full_name": "Validation Tester",
            "password": "StrongPassword123!",
        },
    )
    assert reg.status_code == 201
    headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

    # Invalid publication_year rejected by FastAPI validation
    sample_pdf = make_sample_pdf_bytes("Validation Paper", ["Valid academic abstract content."])
    bad_year = await client.post(
        "/api/papers/upload",
        headers=headers,
        files={"file": ("paper.pdf", sample_pdf, "application/pdf")},
        data={"publication_year": "1750"},
    )
    assert bad_year.status_code == 422

    # Empty file rejected
    empty_up = await client.post(
        "/api/papers/upload",
        headers=headers,
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )
    assert empty_up.status_code == 400

    # Oversized upload rejected with 413
    monkeypatch.setenv("MAX_DOCUMENT_SIZE_MB", "1")
    from app.core.config import get_settings

    get_settings.cache_clear()
    too_big = await client.post(
        "/api/papers/upload",
        headers=headers,
        files={"file": ("big.pdf", b"%PDF-1.4\n" + (b"x" * (1024 * 1024 + 64)), "application/pdf")},
    )
    assert too_big.status_code == 413
    monkeypatch.delenv("MAX_DOCUMENT_SIZE_MB", raising=False)
    get_settings.cache_clear()

    # Invalid sort_by falls back safely without 500 error
    for bad_sort in ["__mapper__", "chunks", "nonexistent_col"]:
        sort_resp = await client.get(f"/api/papers?sort_by={bad_sort}", headers=headers)
        assert sort_resp.status_code == 200

    # Unsupported translation / TTS language rejected cleanly
    bad_tr = await client.post(
        "/api/translation/translate",
        headers=headers,
        json={
            "text": "Hello world",
            "source_language_code": "en-IN",
            "target_language_code": "xx-XX",
        },
    )
    assert bad_tr.status_code == 400

    bad_tts = await client.post(
        "/api/audio/generate",
        headers=headers,
        json={"summary_id": "missing", "language_code": "xx-XX"},
    )
    assert bad_tts.status_code == 400


@pytest.mark.asyncio
async def test_rag_empty_citations_and_foreign_paper_filter(client, monkeypatch):
    # Keep this multi-request workflow independent of other tests' request quotas.
    monkeypatch.setattr("app.core.rate_limit._limiter", None)
    u1 = await client.post(
        "/api/auth/register",
        json={
            "email": "rag_owner@uni.edu",
            "full_name": "RAG Owner",
            "password": "StrongPassword123!",
        },
    )
    u2 = await client.post(
        "/api/auth/register",
        json={
            "email": "rag_other@uni.edu",
            "full_name": "RAG Other",
            "password": "StrongPassword123!",
        },
    )
    h1 = {"Authorization": f"Bearer {u1.json()['access_token']}"}
    h2 = {"Authorization": f"Bearer {u2.json()['access_token']}"}

    pdf1 = make_sample_pdf_bytes(
        "Owner Paper",
        ["Devanagari optical character recognition experiments with synthetic pretraining."],
    )
    pdf2 = make_sample_pdf_bytes(
        "Other User Paper",
        ["Private quantum computing benchmark belonging to user 2."],
    )
    up1 = await client.post(
        "/api/papers/upload",
        headers=h1,
        files={"file": ("owner.pdf", pdf1, "application/pdf")},
    )
    p1_id = up1.json()["id"]
    assert (await wait_for_paper_status(client, h1, p1_id))["status"] == "completed"
    up2 = await client.post(
        "/api/papers/upload",
        headers=h2,
        files={"file": ("other.pdf", pdf2, "application/pdf")},
    )
    p2_id = up2.json()["id"]
    assert (await wait_for_paper_status(client, h2, p2_id))["status"] == "completed"

    conv = await client.post(
        "/api/chat/conversations",
        headers=h1,
        json={"title": "Grounding Test", "paper_ids": [p1_id]},
    )
    conv_id = conv.json()["id"]

    # If LLM explicitly returns cited_source_indices: [], do not attach all retrieved sources
    with patch(
        "app.services.rag_service.sarvam_client.chat_json",
        new=AsyncMock(
            return_value={
                "answer": "The provided excerpts do not mention quantum hardware.",
                "cited_source_indices": [],
                "follow_up_questions": [],
            }
        ),
    ):
        res = await client.post(
            f"/api/chat/conversations/{conv_id}/messages",
            headers=h1,
            json={
                "question": "What does Devanagari OCR say about optical character recognition?",
                "paper_ids": [p1_id, p2_id],
            },
        )
    assert res.status_code == 200
    assert res.json()[1]["citations"] == []

    # Foreign paper_id p2_id was stripped from conversation scope
    conv_detail = await client.get(f"/api/chat/conversations/{conv_id}", headers=h1)
    assert conv_detail.status_code == 200
    assert conv_detail.json()["paper_ids"] == [p1_id]

    messages = f"/api/chat/conversations/{conv_id}/messages"
    question = "What does the paper say about OCR?"
    with patch(
        "app.services.rag_service.vector_service.search_user_chunks", return_value=[]
    ) as search:
        for unavailable in [p2_id, "00000000-0000-0000-0000-000000000000"]:
            rejected = await client.post(
                messages, headers=h1, json={"question": question, "paper_ids": [unavailable]}
            )
            assert rejected.status_code == 400
            assert "selected papers" in rejected.json()["detail"]
        search.assert_not_called()

        # The previous scope survives rejection. Only an explicit reset widens it.
        reused = await client.post(messages, headers=h1, json={"question": question})
        assert reused.status_code == 200
        assert search.call_args.kwargs["paper_ids"] == [p1_id]
        reset = await client.post(
            messages, headers=h1, json={"question": question, "paper_ids": []}
        )
        assert reset.status_code == 200
        assert search.call_args.kwargs["paper_ids"] is None

    invalid = await client.post(
        "/api/chat/conversations", headers=h1, json={"title": "Unavailable", "paper_ids": [p2_id]}
    )
    assert invalid.status_code == 400


@pytest.mark.asyncio
async def test_tts_corrupt_wav_returns_502_without_500(client):
    reg = await client.post(
        "/api/auth/register",
        json={
            "email": "tts_fail@uni.edu",
            "full_name": "TTS Tester",
            "password": "StrongPassword123!",
        },
    )
    headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}
    pdf = make_sample_pdf_bytes(
        "TTS Test Paper",
        ["Long academic abstract sentence for testing multi-segment TTS failure handling. " * 12],
    )
    up = await client.post(
        "/api/papers/upload",
        headers=headers,
        files={"file": ("tts.pdf", pdf, "application/pdf")},
    )
    pid = up.json()["id"]
    assert (await wait_for_paper_status(client, headers, pid))["status"] == "completed"

    with patch(
        "app.services.summary_service.sarvam_client.chat_json",
        new=AsyncMock(
            return_value={
                "concise_summary": "A concise summary sentence. " * 25,
                "detailed_summary": "Detailed summary.",
                "objectives": ["Objective 1"],
                "methodology": "Method",
                "findings": ["Finding 1"],
                "limitations": ["Limitation 1"],
                "conclusions": "Conclusion",
            }
        ),
    ):
        sum_resp = await client.post(
            "/api/summaries/generate",
            headers=headers,
            json={"paper_id": pid, "detail_level": "concise"},
        )
    assert sum_resp.status_code == 201
    sid = sum_resp.json()["id"]

    mock_async = MagicMock()
    mock_async.text_to_speech.convert = AsyncMock(
        return_value=SimpleNamespace(audios=["bm90LWEtd2F2"])  # base64("not-a-wav")
    )
    with patch("app.services.audio_service.sarvam_client.get_async_client", return_value=mock_async):
        aud_resp = await client.post(
            "/api/audio/generate",
            headers=headers,
            json={"summary_id": sid, "language_code": "en-IN"},
        )
    assert aud_resp.status_code == 502
