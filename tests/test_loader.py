"""Unit tests for the PROV-JSON loader — no Ollama required."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from yprovtalk.loader import ProvDocument

MINIMAL_PROV = {
    "prefix": {"ex": "http://example.org/"},
    "entity": {
        "ex:dataset": {"prov:label": "My Dataset"}
    },
    "activity": {
        "ex:train": {
            "prov:startTime": "2024-01-01T00:00:00",
            "prov:endTime":   "2024-01-01T01:00:00"
        }
    },
    "agent": {
        "ex:alice": {"prov:label": "Alice"}
    },
    "wasGeneratedBy": {
        "_:wgb1": {"prov:entity": "ex:dataset", "prov:activity": "ex:train"}
    },
    "wasAssociatedWith": {
        "_:waw1": {"prov:activity": "ex:train", "prov:agent": "ex:alice"}
    }
}


def test_load_returns_prov_document():
    doc = ProvDocument(MINIMAL_PROV)
    assert isinstance(doc, ProvDocument)


def test_nodes_parsed():
    doc = ProvDocument(MINIMAL_PROV)
    assert len(doc.nodes) == 3  # dataset, train, alice


def test_edges_parsed():
    doc = ProvDocument(MINIMAL_PROV)
    assert len(doc.edges) == 2


def test_node_kinds():
    doc = ProvDocument(MINIMAL_PROV)
    kinds = {n["kind"] for n in doc.nodes.values()}
    assert "entity"   in kinds
    assert "activity" in kinds
    assert "agent"    in kinds


def test_label_resolution():
    doc = ProvDocument(MINIMAL_PROV)
    label = doc.label("ex:alice")
    assert label == "Alice"


def test_empty_document():
    doc = ProvDocument({})
    assert isinstance(doc, ProvDocument)
    assert len(doc.nodes) == 0
    assert len(doc.edges) == 0
