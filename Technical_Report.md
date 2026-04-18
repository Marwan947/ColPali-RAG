# Technical Report: Multi-Modal Document Intelligence (RAG-Based QA System)

**DSAI 413 — Assignment 1**

---

## 1. System Architecture

We present a **dual-path** Multi-Modal RAG system combining ColPali visual retrieval with pdfplumber structured extraction for QA over complex documents with text, tables, charts, and figures.

**Path A (Structured Extraction):** `pdfplumber` extracts text, tables, headings, and footnotes. A three-tier strategy handles PDFs with broken spacing: default extraction → layout mode → character-level position reconstruction. A smart chunker performs section-aware splitting (512 chars, 64-char overlap), preserves tables as single markdown chunks with captions, prepends section headings to body chunks, and separates footnotes. All content is stored as Qdrant payload.

**Path B (ColPali Visual Retrieval):** Each page is rendered as an image and embedded using ColPali (`colpali-v1.3` on CUDA, `colSmol-256M` on MPS/CPU). ColPali's PaliGemma backbone produces multi-vector embeddings per page (one vector per spatial patch), stored in Qdrant with native MaxSim late interaction scoring.

**Query Pipeline:** (1) ColPali embeds the query → Qdrant MaxSim retrieves top-K pages with extracted text in payload. (2) Gemini 2.5 Flash receives both page images and structured text in a single multimodal prompt → generates cited answers.

## 2. Key Design Choices

| Decision | Rationale |
|----------|-----------|
| **ColPali for retrieval** | Embeds pages visually — captures text, tables, charts, layout without separate pipelines |
| **Qdrant native MaxSim** | Built-in ColBERT-style multi-vector late interaction search |
| **Dual-path** | ColPali retrieves; pdfplumber gives Gemini precise structured text alongside images |
| **Smart chunking** | Section-aware: headings as context anchors, tables as whole units, footnotes separated |
| **Three-tier text extraction** | Handles PDFs with broken spacing via fallback to character-level reconstruction |
| **Unified Qdrant storage** | Both embeddings (vectors) and text (payload) persist together — survives restarts |
| **MPS support** | Auto device detection (CUDA → MPS → CPU) for Apple Silicon acceleration |

## 3. Technology Stack

| Component | Technology |
|-----------|------------|
| Text/Table Extraction | pdfplumber (three-tier) |
| Smart Chunking | Section-aware sentence-boundary splitting |
| Visual Embeddings | ColPali v1.3 / ColSmol-256M |
| Vector Database | Qdrant (multi-vector + MaxSim) |
| Answer Generation | Gemini 2.5 Flash (Vertex AI) |
| Web Interface | Streamlit |

## 4. Evaluation Results

Benchmarked on 11 queries across two documents ("Attention Is All You Need" and an Agentic AI survey), covering text, table, image, and cross-modal modalities.

| Metric | Result |
|--------|--------|
| **Overall Score** | **82.9%** |
| **Citation Rate** | 81.8% |
| **Keyword Recall** | 66.3% |
| **Extracted Text Usage** | 100% |
| **Avg Latency** | 7.5s/query |

**Scores by Modality:**

| Modality | Score | Example Query |
|----------|-------|---------------|
| **Image** | **93.1%** | Architecture diagram structure, attention visualizations |
| **Text** | **85.4%** | Transformer definition, multi-head attention, agentic AI concepts |
| **Table** | **81.3%** | BLEU scores, training costs, framework comparisons |
| **Cross-modal** | **70.0%** | Key size vs quality (text + Table 3), single vs multi-agent |

**Notable results:** The BLEU score table query achieved ROUGE-1=0.90 and ROUGE-2=0.84. Image queries scored highest (93.1%), validating ColPali's visual retrieval strength. Cross-modal scored lowest (70%) — combining information across modalities remains the hardest task.

## 5. Key Observations

1. **ColPali excels at visual retrieval.** Image/chart queries scored 93.1% — ColPali retrieves correct pages even when queries use different terminology than chart labels, matching visual patterns rather than keywords.

2. **Dual-path improves table accuracy.** The BLEU score query hit ROUGE-2=0.84 because Gemini received both the table image and structured markdown — precise numbers from pdfplumber complemented the visual layout.

3. **Text extraction quality varies by PDF.** Some PDFs encode characters without spacing. Our three-tier fallback (default → layout → character-level) mitigates this, while ColPali remains robust regardless of encoding quality.

4. **Cross-modal reasoning is the hardest task** (70%). Synthesizing information across text explanations and data tables requires the LLM to correlate references, which remains challenging even with dual-path context.

5. **100% extracted text usage** confirms the dual-path design works — every retrieved page had structured text available alongside its image, giving Gemini maximum context for generation.

## 6. Project Structure

```
├── app.py                        # Streamlit web interface
├── cli.py                        # CLI (ingest/query/chat/evaluate)
├── config.py                     # Central configuration
├── src/
│   ├── ingestion/
│   │   ├── pdf_parser.py         # Dual-path: pdfplumber (3-tier) + pdf2image
│   │   └── chunker.py           # Smart section-aware chunking
│   ├── embeddings/
│   │   └── colpali_embedder.py  # ColPali/ColSmol + MPS support
│   ├── retrieval/
│   │   └── colpali_retriever.py # Qdrant MaxSim + text payload
│   ├── generation/
│   │   └── generator.py         # Gemini 2.5 Flash (Vertex AI)
│   └── evaluation/
│       └── evaluator.py         # Benchmark suite (11 queries, 4 modalities)
└── src/pipeline.py               # Dual-path orchestrator
```
