"""Unit tests for the PROV chunker — no Ollama required."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from yprovtalk.loader import ProvDocument
from yprovtalk.chunker import chunk_document

PROV = {
    "prefix": {"ex": "http://example.org/"},
    "entity": {
        "ex:e1": {"prov:label": "Entity One"},
        "ex:e2": {"prov:label": "Entity Two"},
    },
    "activity": {
        "ex:a1": {
            "prov:label": "Activity One",
            "prov:startTime": "2024-01-01T00:00:00",
            "prov:endTime":   "2024-01-01T02:00:00",
        }
    },
    "agent": {
        "ex:ag1": {"prov:label": "Agent One"}
    },
    "wasGeneratedBy": {
        "_:wgb1": {"prov:entity": "ex:e1", "prov:activity": "ex:a1"}
    },
    "used": {
        "_:u1": {"prov:activity": "ex:a1", "prov:entity": "ex:e2"}
    },
    "wasAssociatedWith": {
        "_:waw1": {"prov:activity": "ex:a1", "prov:agent": "ex:ag1"}
    },
    "wasDerivedFrom": {
        "_:wdf1": {"prov:generatedEntity": "ex:e1", "prov:usedEntity": "ex:e2"}
    },
}


def _chunks():
    doc = ProvDocument(PROV)
    return chunk_document(doc)


def test_chunks_non_empty():
    assert len(_chunks()) > 0


def test_summary_chunk_exists():
    types = [c["type"] for c in _chunks()]
    assert "summary" in types


def test_all_chunks_have_text():
    for c in _chunks():
        assert isinstance(c["text"], str)
        assert len(c["text"]) > 0


def test_all_chunks_have_type():
    for c in _chunks():
        assert "type" in c


def test_summary_mentions_node_counts():
    summary = next(c for c in _chunks() if c["type"] == "summary")
    # Should mention entities, activities, etc.
    assert any(k in summary["text"].lower() for k in ("entity", "activit", "agent"))
