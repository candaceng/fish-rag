"""Small fixtures for source links, one-hop expansion, and evidence caps."""

import hashlib
from types import SimpleNamespace

import pytest

pytest.importorskip("bs4")
pytest.importorskip("llama_index.core")

from fishrag.context_expansion import (  # noqa: E402
    build_relationships,
    evidence_block,
    evidence_candidates,
    pack_evidence,
)


def test_relationships_follow_source_structure(tmp_path):
    general = """<main><div class="body-field"><h2>Glossary of terms</h2>
    <dl><dt>Livewell</dt><dd>A compartment for live fish.</dd>
    <dt>Fish sanctuaries</dt><dd>No fishing during closure.</dd></dl></div></main>"""
    zone = """<main><div class="body-field"><h2>Rules</h2><p>General rules.</p>
    <h3>Bass</h3><p>Fish sanctuary rules and livewells.</p>
    <a href="/zone#section-1">Waterbody exceptions</a>
    <a href="/general#section-0">glossary</a>
    <h2>Waterbody exceptions</h2><p>A local closure.</p></div></main>"""
    sources = []
    for source_id, html, path in (("g", general, "general"), ("z", zone, "zone")):
        file = tmp_path / f"{source_id}.html"
        file.write_text(html, encoding="utf-8")
        sources.append(
            {
                "source_id": source_id,
                "local_path": file.name,
                "url": f"https://example.org/{path}",
                "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
            }
        )
    keys = [
        ("g", "Glossary of terms > Livewell"),
        ("g", "Glossary of terms > Fish sanctuaries"),
        ("z", "Rules"),
        ("z", "Rules > Bass"),
        ("z", "Waterbody exceptions"),
    ]
    documents = [
        SimpleNamespace(metadata={"source_id": sid, "section": heading})
        for sid, heading in keys
    ]
    graph = build_relationships(tmp_path, {"sources": sources}, documents)
    leaf = [edge for edge in graph["edges"] if edge["from"] == ["z", "Rules > Bass"]]
    assert [(edge["kind"], edge["to"]) for edge in leaf] == [
        ("parent", ["z", "Rules"]),
        ("explicit_reference", ["z", "Waterbody exceptions"]),
        ("glossary_match", ["g", "Glossary of terms > Fish sanctuaries"]),
        ("glossary_match", ["g", "Glossary of terms > Livewell"]),
    ]
    assert all(edge["source_snapshot_sha256"] == sources[1]["sha256"] for edge in leaf)
    assert graph["unresolved_references"][0]["link_text"] == "glossary"


def test_expansion_is_one_hop_and_deduplicated():
    a, b, c, d = [("s", name) for name in "abcd"]
    dense = [{"key": key} for key in (a, c, b, d)]
    graph = {
        "edges": [
            {"from": a, "to": b, "id": "ab"},
            {"from": a, "to": b, "id": "duplicate"},
            {"from": b, "to": d, "id": "bd"},
        ]
    }
    candidates = evidence_candidates(dense, graph, expand=True, seeds=1, neighbors=2)
    assert [row["key"] for row in candidates] == [a, b, c, d]
    assert candidates[1]["origin"] == "expansion"
    assert candidates[3]["origin"] == "dense"  # No recursive B -> D expansion.


def test_whole_section_budget_and_expansion_overhead():
    def doc(name, text):
        return SimpleNamespace(
            text=text,
            metadata={
                "source_id": "s",
                "title": "Title",
                "section": name,
                "section_url": "https://example.org",
                "regulation_year": None,
                "access_date": "2026-11-28",
            },
        )

    small, large = doc("small", "A complete passage."), doc("large", "long " * 100)
    lookup = {("s", "small"): small, ("s", "large"): large}

    def count(text):
        return len(text.split()) + 2

    cap = count(evidence_block(small))
    candidates = [
        {"key": ("s", "large"), "origin": "dense"},
        {"key": ("s", "small"), "origin": "expansion"},
    ]
    packed = pack_evidence(candidates, lookup, count, max_sections=10, max_tokens=cap)
    assert packed["accepted"][0]["key"] == ("s", "small")
    assert packed["rejected"][0]["reason"] == "token_budget"
    assert packed["evidence_text"] == evidence_block(small)
    assert packed["evidence_tokens"] == packed["expansion_tokens"] + 2 == cap
    assert not packed["text_truncated"]
