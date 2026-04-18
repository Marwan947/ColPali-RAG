# Technical Report: Multi-Modal Document Intelligence (RAG-Based QA System)

**DSAI 413 — Assignment 1**

---

## 1. System Architecture

We present a **dual-path** Multi-Modal RAG system that combines ColPali visual document retrieval with structured text extraction for question answering over complex documents containing text, tables, charts, figures, and footnotes.

### Dual-Path Design

The system operates two parallel ingestion paths that converge at generation time:

- **Path A (Structured Extraction):** Uses `pdfplumber` to extract text, tables, headings, and footnotes from each PDF page. A three-tier text extraction strategy handles PDFs with broken spacing: (1) default extraction with tuned tolerance, (2) layout-preserving mode, (3) character-level reconstruction using physical gaps between characters to detect word boundaries. Text is then structurally classified into headings, body, and footnotes. A smart chunker segments content with sentence-boundary-aware splitting (512 chars, 64-char overlap), preserves tables as single markdown chunks with captions attached, prepends section headings to body chunks, and separates footnotes into their own chunks. All extracted content is stored as payload in Qdrant alongside the page embeddings.

- **Path B (ColPali Visual Retrieval):** Each PDF page is rendered as an image via `pdf2image` and embedded using **ColPali** (`vidore/colpali-v1.3` on CUDA, `vidore/colSmol-256M` on MPS/CPU). ColPali, built on a PaliGemma vision-language backbone, produces **multi-vector embeddings** per page — one vector per spatial patch — capturing text, tables, charts, and layout simultaneously. These embeddings are stored in **Qdrant** with native **MaxSim** (Maximum Similarity) late interaction scoring.

### Query Pipeline

1. **Retrieval (ColPali + Qdrant MaxSim):** The query is embedded by ColPali into a multi-vector representation. Qdrant computes MaxSim scores — for each query token, the maximum dot-product similarity with any page patch is found, then summed across all query tokens (ColBERT-style late interaction). The top-K pages are returned along with their extracted text from the Qdrant payload.

2. **Generation (Gemini 2.5 Flash):** Google's Gemini receives **both** the page images and the extracted structured text/tables in a single multimodal prompt. This allows the LLM to see visual elements (charts, figures, layout) while also having access to clean structured text for precise data extraction. Answers are grounded with `[Page X]` citations.

## 2. Key Design Choices

| Decision | Rationale |
|----------|-----------|
| **ColPali for retrieval** | Embeds pages visually, natively capturing text, tables, charts, and layout without separate extraction pipelines. |
| **Qdrant with native MaxSim** | Built-in `MultiVectorComparator.MAX_SIM` provides production-grade ColBERT-style late interaction search. |
| **Dual-path over ColPali-only** | ColPali excels at retrieval but produces no structured text. Running pdfplumber alongside gives Gemini both visual and textual context — improving accuracy on data-heavy tables and precise figures. |
| **Gemini as generator** | Native multimodal input accepts images and text together in a single prompt. |
| **Smart chunking** | Section-aware splitting: headings prepended as context anchors, paragraphs kept intact, tables preserved as whole units with captions, footnotes separated. |
| **Three-tier text extraction** | Handles PDFs with broken spacing by falling back from default extraction → layout mode → character-level position reconstruction. |
| **MPS/Apple Silicon support** | Automatic device detection (CUDA → MPS → CPU) enables GPU-accelerated embedding on Apple Silicon machines. |
| **Unified Qdrant storage** | Both ColPali embeddings (vectors) and extracted text (payload) stored together — persistent, no data loss on restart. |

## 3. Technology Stack

| Component | Technology |
|-----------|------------|
| Text/Table Extraction | pdfplumber (three-tier strategy) |
| Structural Detection | Regex-based heading, footnote, and table context detection |
| Smart Chunking | Section-aware sentence-boundary splitting |
| Page Rendering | pdf2image (Poppler) |
| Visual Embeddings | ColPali v1.3 / ColSmol-256M (colpali-engine) |
| Vector Database | Qdrant (multi-vector + native MaxSim) |
| Answer Generation | Google Gemini 2.5 Flash (Vertex AI) |
| Web Interface | Streamlit |
| Evaluation | ROUGE-score + keyword recall + heuristic scoring |

## 4. Evaluation Framework

The evaluation suite benchmarks the system across four modality categories:

- **Text:** Direct comprehension queries (e.g., architecture descriptions, policy recommendations)
- **Table:** Structured data extraction (e.g., BLEU scores, fiscal indicators)
- **Image/Chart:** Visual interpretation (e.g., trends from charts, figure descriptions)
- **Cross-modal:** Reasoning across modalities (e.g., comparing table data with textual claims)

### Metrics

| Metric | Description |
|--------|-------------|
| **Keyword Recall** | Fraction of expected domain-specific keywords present in the answer |
| **Citation Rate** | Percentage of answers containing `[Page X]` source citations |
| **ROUGE-1/2/L** | N-gram overlap with reference answers (when provided) |
| **Extracted Text Usage** | Rate at which Path A's structured text contributed to generation |
| **Latency** | End-to-end query time (embedding + retrieval + generation) |

## 5. Observations

1. **ColPali retrieves correct pages with high confidence.** On the "Attention Is All You Need" paper, the top result scored 10.7 (MaxSim), with accurate multi-page retrieval for queries about architecture, results tables, and training details.

2. **The dual-path approach yields accurate, well-cited answers.** For the query "What is the Transformer?", the system produced a 4-sentence answer correctly citing Pages 8, 9, and 10, covering architecture, performance (BLEU scores from tables), training speed, and generalization — demonstrating cross-modal reasoning.

3. **MaxSim provides fine-grained matching.** Unlike single-vector similarity, token-to-patch matching locates specific table cells or chart regions relevant to the query.

4. **Text extraction quality varies by PDF.** Some PDFs encode characters without spacing, producing merged words. Our three-tier extraction strategy (default → layout → character-level reconstruction) mitigates this, but visual retrieval via ColPali remains robust regardless of PDF encoding quality.

5. **MPS acceleration on Apple Silicon** reduces ColPali embedding time compared to CPU, though CUDA remains significantly faster for large documents.

## 6. Project Structure

```
├── app.py                           # Streamlit web interface
├── cli.py                           # CLI (ingest/query/chat/evaluate)
├── config.py                        # Central configuration
├── requirements.txt
├── src/
│   ├── ingestion/
│   │   ├── pdf_parser.py            # Dual-path: pdfplumber (3-tier) + pdf2image
│   │   └── chunker.py              # Smart section-aware chunking
│   ├── embeddings/
│   │   └── colpali_embedder.py     # ColPali/ColSmol + MPS support
│   ├── retrieval/
│   │   └── colpali_retriever.py    # Qdrant MaxSim index + text payload
│   ├── generation/
│   │   └── generator.py            # Gemini 2.5 Flash multimodal generation
│   └── evaluation/
│       └── evaluator.py            # Benchmark suite
└── src/pipeline.py                  # End-to-end dual-path orchestrator
```
