from google.api_core.exceptions import ResourceExhausted
from langchain_core.documents import Document

from backend import rag_pipeline


def test_build_model_candidates_prefers_configured_model(monkeypatch):
    monkeypatch.setattr(rag_pipeline.settings, "GEMINI_MODEL", "custom-model")

    candidates = rag_pipeline._build_model_candidates()

    assert candidates[0] == "custom-model"
    assert "gemini-1.5-flash-latest" in candidates


def test_generate_answer_returns_quota_message(monkeypatch):
    monkeypatch.setattr(rag_pipeline.settings, "GOOGLE_API_KEY", "dummy")

    class FakeModel:
        def generate_content(self, prompt):
            raise ResourceExhausted("quota exceeded")

    monkeypatch.setattr(rag_pipeline.genai, "GenerativeModel", lambda *_args, **_kwargs: FakeModel())

    result = rag_pipeline.generate_answer("question", [Document(page_content="context")])

    assert "temporarily unavailable" in result.lower()
