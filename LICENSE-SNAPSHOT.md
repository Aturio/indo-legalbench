# Snapshot License — `CC-BY-NC-4.0` + Explicit Commercial & Non-Commercial AI Evaluation Rider

**Scope:** This license applies exclusively to the full-text **Track 3 National Retrieval Snapshot** (`retrieval_snapshot.sqlite` / `retrieval_snapshot.sqlite.zst`) and the prebuilt Track 3 MCP sidecar container image (`ghcr.io/aturio/indo-legalbench-mcp:*`) distributed by Pasal.id / Aturio.

*(Underlying official Indonesian statutory texts and Constitutional Court decisions are public legal documents under Indonesian law; this license governs Pasal.id / Aturio's curated compilation, structured parsing, normalized citation graph, force-status annotations, consolidations, and search indices.)*

---

## Base License

Except as expressly expanded by the **Explicit AI Evaluation Rider** below, the National Retrieval Snapshot compilation is licensed under the **Creative Commons Attribution-NonCommercial 4.0 International License (CC-BY-NC-4.0)**:

https://creativecommons.org/licenses/by-nc/4.0/legalcode

---

## Explicit Commercial & Non-Commercial AI Evaluation Rider

Notwithstanding the NonCommercial restriction in CC-BY-NC-4.0, **Pasal.id / Aturio hereby grants any individual, academic institution, non-profit, or commercial organization (including commercial AI laboratories, cloud providers, and benchmark platforms such as Kaggle Benchmarks)** a worldwide, royalty-free, non-exclusive license to download, host internally, execute, and use the National Retrieval Snapshot (`retrieval_snapshot.sqlite`) and its MCP sidecar container for **all AI evaluation and benchmarking purposes**, specifically including:

1. Running IndoLegalBench evaluations (Tracks 1, 2, 2N, and 3) on commercial, proprietary, pre-release, or open-weights AI models and agents.
2. Publishing model evaluation scores, model cards, technical reports, academic papers, and Kaggle Benchmarks or third-party leaderboard entries derived from running IndoLegalBench.
3. Internal R&D evaluation, regression testing, and error analysis of AI models, retrieval pipelines, and agent harnesses.

### Express Prohibitions (Outside the Evaluation Rider)

Without a separate commercial license from Pasal.id / Aturio, you may **not**:
1. Republish, resell, or redistribute `retrieval_snapshot.sqlite` (or substantial portions of its curated structured parse trees, consolidations, or relationship graph) as a standalone or embedded **commercial legal database, legal search engine, legal-tech SaaS product, or commercial API**.
2. Strip attribution or misrepresent the provenance of Pasal.id / Aturio's structured snapshot compilation.

For commercial corpus licensing or API access, contact Pasal.id / Aturio at `https://pasal.id`.
