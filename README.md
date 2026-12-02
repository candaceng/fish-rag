# FishRAG

FishRAG is a Python project for a fishing research assistant using retrieval-augmented generation (RAG). It focuses on bass fishing and Ontario regulations, with Rice Lake near Peterborough as the initial area of interest.

The current implementation covers document ingestion, local retrieval, and evaluation of supporting evidence. Experiments compare dense retrieval, BM25, rank fusion, and context expansion. Source-cited answer generation is planned.

## Implemented pipeline

```text
Official HTML → reviewed sections → chunks → local MiniLM embeddings
Question → dense / BM25 / fused ranking → unique source sections
                                       → optional context expansion
                                       → evidence within a token budget
```

- **Document ingestion and provenance.** Three government sources become 150 reviewed sections. Metadata preserves titles, URLs, publishers, geographic scope, publication/regulation years, access dates, and section headings. SHA-256 checks detect changed snapshots.
- **Local retrieval.** SentenceTransformers embeddings and in-memory cosine similarity provide the dense baseline. Controlled comparisons cover model-aware chunking, BM25 keyword retrieval, and reciprocal rank fusion (RRF).
- **Section-level evaluation.** Rankings are deduplicated by source ID and section heading before calculating Recall@k, MRR@k, and all-required-section coverage at k = 1, 3, 5, 10.
- **Source-derived context expansion.** A deterministic, one-hop relationship graph follows parent sections, explicit references, and glossary matches. Relationship provenance and evidence-budget exclusions are recorded.
- **Reproducible experiments.** Saved local runs include the pinned model revision, settings, input hashes, package versions, rankings, and metrics. Comparisons preserve the source snapshots and benchmark labels.

## Retrieval findings

The initial benchmark contains **20 manually labeled questions**: 17 supported, one partially supported, and two unsupported. The combined metrics below cover the 18 questions with labeled supporting evidence. The partially supported question is scored only for its supported general guidance. Unsupported questions receive diagnostic rankings and remain outside relevance metrics.

Recall measures the fraction of annotated supporting sections found. MRR measures the rank of the first relevant section. **All-required coverage** counts multi-section questions for which every annotated supporting section is retrieved.

### Dense, keyword, and fusion comparisons

Results from the fixed comparison in [notebook 03](notebooks/03_retrieval_experiments.ipynb), using `sentence-transformers/all-MiniLM-L6-v2` on CPU:

| Method | Recall@10 | MRR@10 | All required sections found @10 |
| --- | ---: | ---: | ---: |
| Original dense | 0.935 | 0.907 | 6/9 |
| Model-aware smaller chunks | 0.907 | 0.917 | 5/9 |
| BM25 on original chunks | 0.861 | 0.815 | 6/9 |
| RRF of original dense and BM25 | 0.935 | 0.894 | 6/9 |

The dense baseline reproduced with zero vector drift and identical section rankings. Smaller chunks eliminated truncation across all 248 inputs, including special tokens and repeated regulatory context. However, preserving long parent introductions created 89 body fragments of eight tokens or fewer, and complete coverage fell to 5/9.

RRF improved specific failures: Scugog's waterbody exception moved from rank 10 to 2, and the aggregate-limit definition moved from 17 to 7. Other required sections were demoted, leaving overall complete coverage at 6/9. The general sanctuary and livewell definitions remained outside the top ten for the questions that required them.

### Context expansion under a fixed evidence budget

[Notebook 04](notebooks/04_context_expansion.ipynb) compares dense retrieval with source-derived expansion under the same cap of **10 sections and 2,048 evidence tokens**, including provenance headers. Both methods materialize complete reviewed sections as evidence and log whole-section omissions. These budgeted results are reported separately from the ranking-only comparison above.

| Question set / method | Recall@10 | MRR@10 | All required sections found @10 |
| --- | ---: | ---: | ---: |
| Original benchmark / dense | 0.935 | 0.907 | 6/9 |
| Original benchmark / expanded | 0.981 | 0.889 | 8/9 |
| Fresh questions / dense | 0.929 | 0.782 | 3/4 |
| Fresh questions / expanded | 0.929 | 0.810 | 3/4 |

The fresh set contains eight questions whose labels were frozen before inspecting their rankings: six supported, one partially supported, and one unsupported. Its combined scores cover seven labeled questions. Expansion recovered aggregate-limit and sanctuary definitions on the original benchmark, but fresh complete coverage stayed at 3/4. It also displaced an exact Ganaraska closure passage under the token budget and reduced fresh Recall@3 from 0.786 to 0.643.

**Original dense remains the comparison baseline, and context expansion remains experimental.** The notebooks document improvements and regressions, with separate results for supported questions, supported portions of partial questions, and their combined groups. These small development sets do not establish independent test-set performance.

## Engineering decisions and limitations

The experiments distinguish text encoded for retrieval from text delivered as evidence. MiniLM's 256-token input limit truncated 18 of the original 152 chunks. Materializing full source sections recovered omitted facts for both evidence-selection methods, including a bass feeding preference and a waterbody-specific season. That recovery is separate from the measured benefit of context expansion.

Section coverage also differs from fact coverage. Manual passage reviews check the actual supporting facts and geographic qualifications, while the benchmark tracks required source sections. A first relevant hit can still leave an exception or definition missing.

The corpus consists of Ontario's general fishing regulations, Zone 17 regulations, and the Learn to Fish guide, which includes bass biology and technique advice. The regulations are **2026 snapshots accessed October 31, 2026**. The corpus has no live Rice Lake observations. Similarity scores alone cannot establish answerability or current conditions. Source details and the usage review are tracked in [data/sources.json](data/sources.json).

## Code and experiments

| Location | Contents |
| --- | --- |
| [src/fishrag/](src/fishrag/) | Shared ingestion, ranking/evaluation, and context-expansion modules |
| [01_document_ingestion.ipynb](notebooks/01_document_ingestion.ipynb) | Source loading, extracted-text review, metadata, and chunk inspection |
| [02_retrieval_baseline.ipynb](notebooks/02_retrieval_baseline.ipynb) | Pinned local embeddings, cosine ranking, and baseline metrics |
| [03_retrieval_experiments.ipynb](notebooks/03_retrieval_experiments.ipynb) | Controlled chunking, BM25, and RRF comparisons |
| [04_context_expansion.ipynb](notebooks/04_context_expansion.ipynb) | Source relationships, budgeted evidence, fresh questions, and passage review |
| [evals/](evals/) | Original and fresh manually labeled question sets |
| [tests/](tests/) | Context-expansion regression tests |

Tracked notebooks have cleared outputs and include recorded findings. Downloaded source content and generated artifacts remain local.

## Stack and future scope

The implemented stack uses **Python 3.11+**, setuptools, LlamaIndex core, Beautiful Soup, SentenceTransformers/PyTorch, and NumPy, with JupyterLab, pytest, and Ruff for development. Recorded experiments used Python 3.12.14. Optional `ingestion` and `retrieval` dependency groups keep the package's base dependencies minimal. See [pyproject.toml](pyproject.toml).

Future scope includes source-cited answer generation with the OpenAI API, answer-faithfulness evaluation, Chroma persistence, and a Streamlit interface. The current experiments concentrate on retrieval quality and evidence completeness ahead of those integrations.

## License

Code is licensed under the [MIT License](LICENSE). Third-party source documents retain their own licenses and usage terms.
