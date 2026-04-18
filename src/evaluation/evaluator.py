from __future__ import annotations

"""Evaluation suite for the dual-path RAG system.

Benchmarks retrieval and generation across text, table, image, and
cross-modal queries. Supports both heuristic scoring and ROUGE-based
scoring when reference answers are provided.
"""

import json
import time
from dataclasses import dataclass
from pathlib import Path

from src.pipeline import RAGPipeline


@dataclass
class EvalCase:
    question: str
    modality: str  # "text", "table", "image", "cross-modal"
    difficulty: str = "medium"  # "easy", "medium", "hard"
    expected_answer: str = ""  # Reference answer for ROUGE scoring
    expected_keywords: list[str] | None = None  # Key terms that should appear


DEFAULT_BENCHMARK = [
    EvalCase(
        question="What is the overall GDP growth rate mentioned in the report?",
        modality="text",
        difficulty="easy",
        expected_keywords=["GDP", "growth", "percent", "%"],
    ),
    EvalCase(
        question="What are the key fiscal indicators shown in the summary table?",
        modality="table",
        difficulty="medium",
        expected_keywords=["fiscal", "deficit", "revenue", "expenditure"],
    ),
    EvalCase(
        question="What trend does the inflation chart show over the past 5 years?",
        modality="image",
        difficulty="medium",
        expected_keywords=["inflation", "trend", "increase", "decrease"],
    ),
    EvalCase(
        question="How does the debt-to-GDP ratio compare to the regional average?",
        modality="cross-modal",
        difficulty="hard",
        expected_keywords=["debt", "GDP", "ratio", "regional", "average"],
    ),
    EvalCase(
        question="What policy recommendations does the report make regarding monetary policy?",
        modality="text",
        difficulty="medium",
        expected_keywords=["policy", "monetary", "recommend"],
    ),
    EvalCase(
        question="What is the unemployment rate and how has it changed?",
        modality="table",
        difficulty="easy",
        expected_keywords=["unemployment", "rate", "%"],
    ),
]


def _compute_rouge(prediction: str, reference: str) -> dict:
    """Compute ROUGE-1, ROUGE-2, and ROUGE-L scores."""
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(
            ["rouge1", "rouge2", "rougeL"], use_stemmer=True
        )
        scores = scorer.score(reference, prediction)
        return {
            "rouge1": round(scores["rouge1"].fmeasure, 3),
            "rouge2": round(scores["rouge2"].fmeasure, 3),
            "rougeL": round(scores["rougeL"].fmeasure, 3),
        }
    except ImportError:
        return {}


def _keyword_recall(answer: str, keywords: list[str]) -> float:
    """Fraction of expected keywords found in the answer."""
    if not keywords:
        return 0.0
    answer_lower = answer.lower()
    found = sum(1 for kw in keywords if kw.lower() in answer_lower)
    return round(found / len(keywords), 3)


class RAGEvaluator:
    """Evaluates the dual-path RAG pipeline across modalities."""

    def __init__(self, pipeline: RAGPipeline):
        self.pipeline = pipeline

    def evaluate(self, cases: list[EvalCase] | None = None) -> dict:
        cases = cases or DEFAULT_BENCHMARK
        results = []

        for case in cases:
            start = time.time()
            response = self.pipeline.query(case.question)
            latency = time.time() - start

            pages = self.pipeline.get_retrieved_pages(case.question)
            answer = response["answer"]

            # --- Scoring ---
            has_citation = "[Page" in answer or "[page" in answer
            not_found = "cannot find" in answer.lower()

            # Heuristic score
            score = 0.0
            if not not_found:
                score += 0.3  # Has an answer
            if has_citation:
                score += 0.2  # Has page citations
            if response["citations"]:
                score += 0.1  # Retrieval returned results

            # Keyword recall (0.0–0.4 contribution)
            kw_recall = 0.0
            if case.expected_keywords:
                kw_recall = _keyword_recall(answer, case.expected_keywords)
                score += kw_recall * 0.4

            # ROUGE scores (if reference answer provided)
            rouge = {}
            if case.expected_answer:
                rouge = _compute_rouge(answer, case.expected_answer)

            score = round(min(score, 1.0), 3)

            # Check if extracted text was used
            has_extracted = any(
                c.get("extracted_text", "") for c in response.get("citations", [])
            )

            result = {
                "question": case.question,
                "modality": case.modality,
                "difficulty": case.difficulty,
                "answer": answer,
                "pages_retrieved": [p.page_number for p in pages],
                "citations_count": len(response["citations"]),
                "has_citation": has_citation,
                "has_extracted_text": has_extracted,
                "not_found": not_found,
                "keyword_recall": kw_recall,
                "rouge": rouge,
                "score": score,
                "latency_seconds": round(latency, 2),
            }
            results.append(result)

        return self._aggregate(results)

    def _aggregate(self, results: list[dict]) -> dict:
        scores = [r["score"] for r in results]
        by_modality = {}
        for r in results:
            by_modality.setdefault(r["modality"], []).append(r["score"])

        return {
            "overall_score": round(sum(scores) / len(scores), 3) if scores else 0,
            "total_cases": len(results),
            "avg_latency": round(
                sum(r["latency_seconds"] for r in results) / len(results), 2
            ),
            "citation_rate": round(
                sum(1 for r in results if r["has_citation"]) / len(results), 3
            ),
            "avg_keyword_recall": round(
                sum(r["keyword_recall"] for r in results) / len(results), 3
            ),
            "extracted_text_usage": round(
                sum(1 for r in results if r["has_extracted_text"]) / len(results), 3
            ),
            "by_modality": {
                mod: round(sum(s) / len(s), 3)
                for mod, s in by_modality.items()
            },
            "detailed_results": results,
        }

    def save_report(self, results: dict, output_path: str | Path = "evaluation_report.json"):
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Report saved to {output_path}")

    def print_report(self, results: dict):
        print("\n" + "=" * 70)
        print("  DUAL-PATH RAG EVALUATION REPORT (ColPali + pdfplumber + Gemini)")
        print("=" * 70)
        print(f"  Overall Score:       {results['overall_score']:.1%}")
        print(f"  Total Cases:         {results['total_cases']}")
        print(f"  Avg Latency:         {results['avg_latency']}s")
        print(f"  Citation Rate:       {results['citation_rate']:.1%}")
        print(f"  Keyword Recall:      {results['avg_keyword_recall']:.1%}")
        print(f"  Extracted Text Used: {results['extracted_text_usage']:.1%}")
        print()
        print("  Scores by Modality:")
        for mod, score in results["by_modality"].items():
            print(f"    {mod:15s} {score:.1%}")
        print()
        print("  Detailed Results:")
        for r in results["detailed_results"]:
            icon = "✓" if r["score"] >= 0.7 else "△" if r["score"] >= 0.4 else "✗"
            txt = "T" if r["has_extracted_text"] else " "
            print(
                f"    {icon} [{r['modality']:12s}] [{txt}] "
                f"{r['question'][:48]:48s}  "
                f"score={r['score']:.0%}  kw={r['keyword_recall']:.0%}  "
                f"{r['latency_seconds']}s"
            )
            if r["rouge"]:
                print(f"      ROUGE-1={r['rouge']['rouge1']}  "
                      f"ROUGE-2={r['rouge']['rouge2']}  "
                      f"ROUGE-L={r['rouge']['rougeL']}")
        print("=" * 70)
