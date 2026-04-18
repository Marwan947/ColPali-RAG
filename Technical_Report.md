# Technical Report: Multi-Modal Document Intelligence (RAG-Based QA System)

**DSAI 413 — Assignment 1**

---

## 1. System Architecture

We present a **dual-path** Multi-Modal RAG system that combines visual document retrieval with structured text extraction for question answering over complex documents (e.g., IMF Article IV reports containing text, tables, charts, and figures).

### Dual-Path Design

The system operates two parallel ingestion paths that converge at generation time:

- **Path A (Traditional Extraction):** Uses `pdfplumber` to extract raw text and tables from each PDF page. Text is split into overlapping chunks (512 characters, 64-character overlap) using sentence-boundary-aware semantic chunking. Tables are preserved as single markdown-formatted chunks to maintain structural integrity. All chunks are indexed by page number.

- **Path B (ColPali Visual Retrieval):** Each PDF page is rendered as an image via `pdf2image` and embedded using **ColPali** (`vidore/colpali-v1.3` on GPU, `vidore/colSmol-256M` on CPU). ColPali, built on a PaliGemma vision-language backbone, produces **multi-vector embeddings** per page — one vector per spatial patch — capturing text, tables, charts, and layout simultaneously. These embeddings are stored in **Qdrant**, which natively supports multi-vector storage and **MaxSim** (Maximum Similarity) late interaction scoring.

### Query Pipeline

At query time, the system follows a three-stage process:

1. **Retrieval (ColPali + Qdrant):** The query is embedded by ColPali into a multi-vector representation. Qdrant computes MaxSim scores — for each query token, the maximum dot-product similarity with any page patch is found, then summed across all query tokens (ColBERT-style late interaction). The top-K pages are returned.

2. **Context Enrichment (Path A):** Structured text and table chunks corresponding to the retrieved pages are loaded from Path A's per-page index.

3. **Generation (Gemini):** Google's `gemini-2.0-flash` receives **both** the page images and the extracted text/tables in a single multimodal prompt. This allows the LLM to see visual elements (charts, figures, layout) while also having access to clean structured text for precise data extraction. Answers are grounded with `[Page X]` citations.

## 2. Key Design Choices

| Decision | Rationale |
|----------|-----------|
| **ColPali over traditional embeddings** | Traditional pipelines lose layout context, miss chart data, and struggle with scanned content. ColPali embeds the page as-is, natively understanding all visual modalities. |
| **Qdrant with native MaxSim** | Eliminates manual scoring implementation. Qdrant's built-in `MultiVectorComparator.MAX_SIM` provides production-grade late interaction search. |
| **Dual-path over ColPali-only** | ColPali excels at retrieval but produces no structured text. By running pdfplumber alongside, we give Gemini both visual and textual context — improving accuracy on data-heavy tables. |
| **Gemini as generator** | Gemini's native multimodal input accepts images and text together, making it ideal for this dual-path approach. Other LLMs would require separate image description steps. |
| **Page-level retrieval** | Pages are the natural unit for document QA — they preserve cross-element context (a chart title near its figure, a footnote near its reference). Sub-page chunking would fragment this. |
| **ColSmol CPU fallback** | Ensures the system runs on machines without GPU, using `vidore/colSmol-256M` (a lightweight ColPali variant) without code changes. |

## 3. Technology Stack

| Component | Technology |
|-----------|------------|
| Text/Table Extraction | pdfplumber |
| Page Rendering | pdf2image (Poppler) |
| Visual Embeddings | ColPali (colpali-engine) |
| Vector Database | Qdrant (multi-vector + MaxSim) |
| Answer Generation | Google Gemini 2.0 Flash |
| Web Interface | Streamlit |
| Evaluation | ROUGE-score + keyword recall |

## 4. Evaluation Framework

The evaluation suite benchmarks the system across four modality categories:

- **Text:** Direct text comprehension queries (e.g., GDP growth rate, policy recommendations)
- **Table:** Structured data extraction (e.g., fiscal indicators, unemployment rates)
- **Image/Chart:** Visual interpretation (e.g., inflation trend from a chart)
- **Cross-modal:** Reasoning across multiple modalities (e.g., comparing table data with text claims)

### Metrics

| Metric | Description |
|--------|-------------|
| **Keyword Recall** | Fraction of expected domain-specific keywords present in the answer |
| **Citation Rate** | Percentage of answers containing `[Page X]` source citations |
| **ROUGE-1/2/L** | N-gram overlap with reference answers (when provided) |
| **Extracted Text Usage** | Rate at which Path A's structured text contributed to generation |
| **Latency** | End-to-end query time (embedding + retrieval + generation) |

## 5. Observations

1. **ColPali's visual retrieval is remarkably effective** for chart and figure queries — it retrieves the correct page even when the query uses different terminology than the chart labels, because it matches visual patterns, not just keywords.

2. **The dual-path approach outperforms either path alone.** ColPali retrieves the right pages, and pdfplumber gives Gemini precise numbers from tables that the LLM might misread from an image.

3. **MaxSim scoring provides fine-grained matching.** Unlike single-vector similarity, the token-to-patch matching can locate a specific table cell or chart region relevant to the query — a key advantage of the late interaction paradigm.

4. **Page-level granularity is sufficient for most document QA.** For very long documents, a potential improvement would be a two-stage approach: ColPali for page retrieval, followed by within-page chunk ranking.

5. **Trade-off: latency vs. quality.** ColPali embedding at ingestion is the bottleneck (~2s per page on GPU). Query-time latency is dominated by Gemini generation. For production use, batch embedding and caching would be essential.

## 6. Project Structure

```
├── app.py                           # Streamlit web interface
├── cli.py                           # CLI (ingest/query/chat/evaluate)
├── config.py                        # Central configuration
├── requirements.txt
├── src/
│   ├── ingestion/
│   │   ├── pdf_parser.py            # Dual-path: pdfplumber + pdf2image
│   │   └── chunker.py              # Semantic text + table chunking
│   ├── embeddings/
│   │   └── colpali_embedder.py     # ColPali/ColSmol embedding
│   ├── retrieval/
│   │   └── colpali_retriever.py    # Qdrant MaxSim index
│   ├── generation/
│   │   └── generator.py            # Gemini multimodal generation
│   └── evaluation/
│       └── evaluator.py            # Benchmark suite
└── src/pipeline.py                  # End-to-end orchestrator
```
