"""
chunker.py — convert a ProvDocument into a list of text chunks for RAG retrieval.

Each chunk is a dict:
  {
    "id":   str,          # unique chunk id
    "type": str,          # "summary" | "node" | "relations" | "agent_summary"
    "text": str,          # the chunk text to embed and retrieve
  }

Design goals:
- Each chunk is self-contained (readable without other chunks)
- Chunks are dense with PROV facts
- Max ~400 words per chunk to fit embedding context
"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .loader import ProvDocument

_MAX_NODES_PER_CHUNK = {    # batch size per kind
    "entity":   8,
    "activity": 3,          # activities tend to have many attributes
    "agent":    10,
}
_MAX_ATTRS_PER_NODE = 15   # max attributes shown per node in a batch chunk
_MAX_REL_EXAMPLES   = 25   # relation examples shown per relation-type chunk
_MAX_CHUNK_CHARS    = 2000  # hard cap: nomic-embed-text has ~2048 token context


def _fmt_attrs(attrs: dict, indent: str = "  ", max_attrs: int = 0) -> str:
    """Format node/edge attributes as indented key=value lines."""
    lines = []
    items = list(attrs.items())
    if max_attrs and len(items) > max_attrs:
        items = items[:max_attrs]
        _truncated = True
    else:
        _truncated = False
    for k, v in items:
        if k.startswith("prov:") and k in ("prov:startTime", "prov:endTime",
                                            "prov:startedAtTime", "prov:endedAtTime"):
            # keep timestamps but under a nicer label
            label = "startTime" if "start" in k.lower() else "endTime"
            lines.append(f"{indent}{label} = {v}")
        elif k.startswith("prov:") and k in ("prov:type", "prov:label", "prov:role",
                                              "prov:value", "prov:location"):
            local = k.split(":", 1)[1]
            lines.append(f"{indent}{local} = {v}")
        elif k.startswith("prov:"):
            # skip internal prov relation-role keys stored in edge attrs
            continue
        else:
            local = k.split(":", 1)[-1]  # strip namespace prefix (ex:accuracy -> accuracy)
            v_str = str(v)
            if len(v_str) > 120:
                v_str = v_str[:117] + "..."
            lines.append(f"{indent}{local} = {v_str}")
    if _truncated:
        lines.append(f"{indent}... ({len(attrs) - max_attrs} more attributes)")
    return "\n".join(lines)


def _time_range(doc: ProvDocument) -> tuple[str, str]:
    """Find earliest start and latest end time across all activity nodes."""
    starts, ends = [], []
    for n in doc.nodes.values():
        if n["kind"] != "activity":
            continue
        a = n["attrs"]
        for k in ("prov:startTime", "prov:startedAtTime"):
            if k in a and isinstance(a[k], str):
                starts.append(a[k])
        for k in ("prov:endTime", "prov:endedAtTime"):
            if k in a and isinstance(a[k], str):
                ends.append(a[k])
    return (min(starts) if starts else ""), (max(ends) if ends else "")


def _relation_counts(doc: ProvDocument) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for e in doc.edges:
        counts[e["relation"]] += 1
    return dict(counts)


def _node_relations_text(node_id: str, doc: ProvDocument) -> tuple[str, str]:
    """Return (incoming_text, outgoing_text) summarising a node's immediate edges."""
    # outgoing: source = this node, following edges to their targets
    out_by_rel: dict[str, list[str]] = defaultdict(list)
    for idx in doc.out_edges.get(node_id, []):
        e = doc.edges[idx]
        label = doc.label(e["target"])
        out_by_rel[e["relation"]].append(label)

    # incoming: target = this node
    in_by_rel: dict[str, list[str]] = defaultdict(list)
    for idx in doc.in_edges.get(node_id, []):
        e = doc.edges[idx]
        label = doc.label(e["source"])
        in_by_rel[e["relation"]].append(label)

    def _fmt_rel_group(by_rel: dict[str, list[str]]) -> str:
        parts = []
        for rel, ids in by_rel.items():
            sample = ", ".join(ids[:5])
            suffix = f" (and {len(ids)-5} more)" if len(ids) > 5 else ""
            parts.append(f"  {rel}: {sample}{suffix}")
        return "\n".join(parts) if parts else "  (none)"

    return _fmt_rel_group(in_by_rel), _fmt_rel_group(out_by_rel)


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def chunk_document(doc: ProvDocument) -> list[dict]:
    """Return all chunks for *doc*."""
    chunks: list[dict] = []

    # ── 1. Summary chunk ─────────────────────────────────────────────────────
    by_kind: dict[str, int] = defaultdict(int)
    for n in doc.nodes.values():
        by_kind[n["kind"]] += 1

    rel_counts = _relation_counts(doc)
    t_start, t_end = _time_range(doc)
    agents = [doc.label(n["id"]) for n in doc.nodes.values() if n["kind"] == "agent"]
    ns_text = "; ".join(f"{k} -> {v}" for k, v in doc.prefixes.items()) or "none"

    summary_lines = [
        "[DOCUMENT SUMMARY]",
        f"File: {doc.name or '(unnamed)'}",
        (f"Total nodes: {len(doc.nodes)} "
        f"({by_kind.get('entity',0)} entities, "
        f"{by_kind.get('activity',0)} activities, "
        f"{by_kind.get('agent',0)} agents)"),
        f"Total relations: {len(doc.edges)}",
    ]
    if rel_counts:
        rel_str = ", ".join(f"{r} ({c})" for r, c in sorted(rel_counts.items(),
                                                              key=lambda x: -x[1]))
        summary_lines.append(f"Relation types: {rel_str}")
    if t_start or t_end:
        summary_lines.append(f"Time range: {t_start or '?'} → {t_end or '?'}")
    if agents:
        summary_lines.append("Agents: " + ", ".join(agents[:10]))
    if doc.bundles:
        summary_lines.append("Bundles: " + ", ".join(doc.bundles[:10]))
    else:
        summary_lines.append("Bundles: none")
    summary_lines.append(f"Namespaces: {ns_text}")

    chunks.append({"id": "summary", "type": "summary", "text": "\n".join(summary_lines)})

    # ── 2. Node chunks (batched by kind) ─────────────────────────────────────
    for kind in ("entity", "activity", "agent"):
        nodes_of_kind = [n for n in doc.nodes.values() if n["kind"] == kind]
        batch_size = _MAX_NODES_PER_CHUNK[kind]
        for batch_start in range(0, max(1, len(nodes_of_kind)), batch_size):
            batch = nodes_of_kind[batch_start: batch_start + batch_size]
            lines = [f"[{kind.upper()} NODES — batch {batch_start // batch_size + 1}]"]
            for n in batch:
                nid = n["id"]
                label = doc.label(nid)
                label_str = f" | label: {label}" if label != nid else ""
                lines.append(f"\n{kind.upper()}: {nid}{label_str}")
                attr_text = _fmt_attrs(n["attrs"], max_attrs=_MAX_ATTRS_PER_NODE)
                if attr_text:
                    lines.append("Attributes:")
                    lines.append(attr_text)
                in_text, out_text = _node_relations_text(nid, doc)
                lines.append(f"Incoming relations:\n{in_text}")
                lines.append(f"Outgoing relations:\n{out_text}")

            chunks.append({
                "id": f"{kind}_batch_{batch_start // batch_size}",
                "type": "node",
                "text": "\n".join(lines),
            })

    # ── 3. Relations-by-type chunks ───────────────────────────────────────────
    edges_by_rel: dict[str, list] = defaultdict(list)
    for e in doc.edges:
        edges_by_rel[e["relation"]].append(e)

    for rel, edges in edges_by_rel.items():
        lines = [f"[RELATIONS: {rel} — {len(edges)} total]"]
        for e in edges[:_MAX_REL_EXAMPLES]:
            src_label = doc.label(e["source"])
            dst_label = doc.label(e["target"])
            attr_text = _fmt_attrs(e["attrs"], indent="    ")
            attr_suffix = f"\n{attr_text}" if attr_text else ""
            lines.append(f"  {src_label}  --[{rel}]-->  {dst_label}{attr_suffix}")
        if len(edges) > _MAX_REL_EXAMPLES:
            lines.append(f"  ... and {len(edges) - _MAX_REL_EXAMPLES} more.")
        chunks.append({"id": f"rel_{rel}", "type": "relations", "text": "\n".join(lines)})

    # ── 4. Agent detail chunks ────────────────────────────────────────────────
    for n in doc.nodes.values():
        if n["kind"] != "agent":
            continue
        nid = n["id"]
        label = doc.label(nid)
        lines = [f"[AGENT DETAIL: {label}]"]

        # activities this agent was associated with (wasAssociatedWith)
        assoc = [
            doc.label(doc.edges[i]["source"])
            for i in doc.in_edges.get(nid, [])
            if doc.edges[i]["relation"] == "wasAssociatedWith"
        ]
        # entities attributed to this agent
        attrib = [
            doc.label(doc.edges[i]["source"])
            for i in doc.in_edges.get(nid, [])
            if doc.edges[i]["relation"] == "wasAttributedTo"
        ]
        # actedOnBehalfOf
        behalf = [
            doc.label(doc.edges[i]["source"])
            for i in doc.in_edges.get(nid, [])
            if doc.edges[i]["relation"] == "actedOnBehalfOf"
        ]

        if assoc:
            lines.append(f"Associated activities: {', '.join(assoc[:20])}")
        if attrib:
            lines.append(f"Attributed entities: {', '.join(attrib[:20])}")
        if behalf:
            lines.append(f"Agents acting on behalf: {', '.join(behalf[:10])}")
        attr_text = _fmt_attrs(n["attrs"])
        if attr_text:
            lines.append("Attributes:")
            lines.append(attr_text)

        chunks.append({"id": f"agent_{nid}", "type": "agent_summary",
                        "text": "\n".join(lines)})

    # Apply hard character limit to all chunks to stay within embedding context
    for c in chunks:
        if len(c["text"]) > _MAX_CHUNK_CHARS:
            c["text"] = c["text"][:_MAX_CHUNK_CHARS] + "\n[... truncated]"

    return chunks
