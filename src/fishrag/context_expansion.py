"""Source-derived relationships and deterministic, budgeted evidence selection."""

import hashlib
import json
import re
from urllib.parse import urldefrag, urljoin, urlsplit

from bs4 import BeautifulSoup

from fishrag.ingestion import extract_sections


def section_key(document):
    return document.metadata["source_id"], document.metadata["section"]


def words(text):
    """Small explicit plural normalization, not a trained semantic linker."""
    result = []
    for word in re.findall(r"[a-z0-9]+", text.casefold()):
        if len(word) > 4 and word.endswith("ies"):
            word = word[:-3] + "y"
        elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        result.append(word)
    return result


def _page(url):
    parsed = urlsplit(url)
    return parsed.netloc.removeprefix("www."), parsed.path.rstrip("/")


def build_relationships(root, manifest, documents):
    """Read source relationships without accepting queries or benchmark labels."""
    lookup = {section_key(doc): doc for doc in documents}
    order = {key: index for index, key in enumerate(lookup)}
    sources = {source["source_id"]: source for source in manifest["sources"]}
    pages = {_page(source["url"]): source["source_id"] for source in sources.values()}
    parsed, plain, h2s = {}, {}, {}
    for source_id, source in sources.items():
        raw = (root / source["local_path"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == source["sha256"]
        body = BeautifulSoup(raw.decode("utf-8"), "html.parser").select_one(
            "main .body-field"
        )
        plain.update(
            {
                (
                    source_id,
                    " > ".join(path) or "Introduction (before first heading)",
                ): text
                for path, _, text in extract_sections(body)
            }
        )
        h2s[source_id] = [tag.get_text(" ", strip=True) for tag in body.find_all("h2")]
        for term in body.select("dl > dt"):
            term.name = "h3"
        for tag in body.find_all("dl"):
            tag.unwrap()
        parsed[source_id] = body

    edges, unresolved = [], []

    def add(source_key, target_key, kind, evidence, position=0):
        if source_key == target_key or target_key not in lookup:
            return
        record = {
            "from": list(source_key),
            "to": list(target_key),
            "kind": kind,
            "source_url": sources[source_key[0]]["url"],
            "source_snapshot_sha256": sources[source_key[0]]["sha256"],
            "evidence": evidence,
            "source_position": position,
        }
        record["id"] = hashlib.sha256(
            json.dumps(record, sort_keys=True).encode()
        ).hexdigest()[:16]
        edges.append(record)

    # Only ancestors that actually have extracted text become neighbors.
    for key in lookup:
        path = key[1].split(" > ")
        for depth in range(len(path) - 1, 0, -1):
            parent = key[0], " > ".join(path[:depth])
            if parent in lookup:
                add(key, parent, "parent", {"heading_path": path})
                break

    # Resolve only downloaded targets with a unique matching section label.
    # Broad page/container references are logged, never expanded to every child.
    for source_id, body in parsed.items():
        heading_path = {}
        for tag in body.find_all(["h2", "h3", "h4", "h5", "h6", "a"]):
            if tag.name != "a":
                level = int(tag.name[1])
                heading_path = {
                    n: text for n, text in heading_path.items() if n < level
                }
                heading_path[level] = tag.get_text(" ", strip=True)
                continue
            if not tag.get("href"):
                continue
            owner = source_id, " > ".join(heading_path.values())
            if owner not in lookup:
                continue
            href = urljoin(sources[source_id]["url"], tag["href"])
            base, fragment = urldefrag(href)
            target_source = pages.get(_page(base))
            label = tag.get_text(" ", strip=True)
            candidates = []
            if target_source:
                candidates = [
                    key
                    for key in lookup
                    if key[0] == target_source
                    and words(key[1].split(" > ")[-1]) == words(label)
                ]
            # The pages use JS-generated section-N anchors, absent from raw HTML.
            # Require the link label to agree with the H2 ordinal if given.
            ordinal = re.fullmatch(r"section-(\d+)", fragment)
            if ordinal and target_source:
                index = int(ordinal[1])
                if index >= len(h2s[target_source]) or words(
                    h2s[target_source][index]
                ) != words(label):
                    candidates = []
            evidence = {
                "link_text": label,
                "href": href,
                "owner_heading": owner[1],
                "resolution": "unique label; H2 ordinal cross-check if present",
            }
            if len(candidates) == 1:
                add(owner, candidates[0], "explicit_reference", evidence)
            else:
                unresolved.append(
                    {
                        "from": list(owner),
                        **evidence,
                        "reason": "outside corpus, broad container, or ambiguous label",
                    }
                )

    # Inferred glossary relationships: every meaningful label component must
    # occur in the source heading/body. Parenthetical labels yield two aliases.
    # These are lexical hypotheses, not claims of a legal citation.
    stop = {"and", "or", "of", "the", "for", "including", "a", "an", "to"}
    glossary = [key for key in lookup if key[1].startswith("Glossary of terms > ")]
    for key in lookup:
        text = key[1] + "\n\n" + plain[key]
        tokens = words(text)
        for target in glossary:
            label = target[1].split(" > ")[-1]
            match = re.fullmatch(r"(.*?)\s*\((.*?)\)\s*(.*)", label)
            aliases = (
                [label]
                if not match
                else [f"{match[1]} {match[3]}", f"{match[2]} {match[3]}"]
            )
            for alias in aliases:
                required = [word for word in words(alias) if word not in stop]
                if required and all(word in tokens for word in required):
                    positions = [tokens.index(word) for word in required]
                    add(
                        key,
                        target,
                        "glossary_match",
                        {
                            "glossary_label": label,
                            "matched_alias": alias,
                            "required_normalized_terms": required,
                            "token_positions": positions,
                            "text_basis": "heading and own text; no copied parent text",
                            "source_excerpt": text[:400],
                            "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                        },
                        min(positions),
                    )
                    break

    unique = {edge["id"]: edge for edge in edges}
    priority = {"parent": 0, "explicit_reference": 1, "glossary_match": 2}
    edges = sorted(
        unique.values(),
        key=lambda edge: (
            order[tuple(edge["from"])],
            priority[edge["kind"]],
            edge["source_position"],
            order[tuple(edge["to"])],
            edge["id"],
        ),
    )
    return {"edges": edges, "unresolved_references": unresolved}


def evidence_candidates(dense, graph, expand=False, seeds=3, neighbors=2):
    """Interleave each seed with at most two new one-hop targets; dense-fill last."""
    adjacency = {}
    for edge in graph["edges"]:
        adjacency.setdefault(tuple(edge["from"]), []).append(edge)
    result, seen = [], set()

    def emit(key, origin, dense_rank=None, edge=None):
        if key in seen:
            return False
        seen.add(key)
        result.append(
            {
                "key": key,
                "origin": origin,
                "dense_rank": dense_rank,
                "relationship": edge,
            }
        )
        return True

    if expand:
        for rank, row in enumerate(dense[:seeds], 1):
            key = tuple(row["key"])
            emit(key, "dense", rank)
            added = 0
            for edge in adjacency.get(key, []):
                if emit(tuple(edge["to"]), "expansion", edge=edge):
                    added += 1
                if added == neighbors:
                    break
    for rank, row in enumerate(dense, 1):
        emit(tuple(row["key"]), "dense", rank)
    return result


def evidence_block(document):
    """Identical full-section evidence representation for both methods."""
    meta = document.metadata
    return (
        f"Source: {meta['source_id']}\nTitle: {meta['title']}\n"
        f"URL: {meta['section_url']}\nSection: {meta['section']}\n"
        f"Regulation year: {meta['regulation_year']}\n"
        f"Access date: {meta['access_date']}\n\n{document.text}"
    )


def pack_evidence(candidates, lookup, token_count, max_sections=10, max_tokens=2048):
    """Pack whole sections, counting the actual serialized bundle and specials."""
    accepted, rejected, blocks = [], [], []
    current_tokens = token_count("")
    for candidate in candidates:
        key = tuple(candidate["key"])
        block = evidence_block(lookup[key])
        reason = None
        if len(accepted) == max_sections:
            reason = "section_cap"
        trial = "\n\n---\n\n".join([*blocks, block])
        trial_tokens = token_count(trial)
        if not reason and trial_tokens > max_tokens:
            reason = "token_budget"
        if reason:
            rejected.append(
                {
                    **candidate,
                    "reason": reason,
                    "section_tokens_with_specials": token_count(block),
                }
            )
            continue
        accepted.append(
            {
                **candidate,
                "marginal_tokens": trial_tokens - current_tokens,
                "text": block,
                "metadata": dict(lookup[key].metadata),
            }
        )
        blocks.append(block)
        current_tokens = trial_tokens
    expansion_tokens = sum(
        row["marginal_tokens"] for row in accepted if row["origin"] == "expansion"
    )
    assert current_tokens <= max_tokens and len(accepted) <= max_sections
    assert len({row["key"] for row in accepted}) == len(accepted)
    return {
        "accepted": accepted,
        "rejected": rejected,
        "evidence_text": "\n\n---\n\n".join(blocks),
        "unique_sections": len(accepted),
        "evidence_tokens": current_tokens,
        "expansion_sections": sum(row["origin"] == "expansion" for row in accepted),
        "expansion_tokens": expansion_tokens,
        "text_truncated": False,
    }
