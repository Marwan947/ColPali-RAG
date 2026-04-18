"""CLI interface for the dual-path RAG system."""

import argparse
from pathlib import Path

from src.pipeline import RAGPipeline
from src.evaluation.evaluator import RAGEvaluator


def cmd_ingest(args, pipeline: RAGPipeline):
    for pdf in args.files:
        path = Path(pdf)
        if not path.exists():
            print(f"Error: {pdf} not found")
            continue
        stats = pipeline.ingest(path)
        print(f"Stats: {stats}")


def cmd_query(args, pipeline: RAGPipeline):
    if pipeline.page_count == 0:
        print("No documents indexed. Run 'ingest' first.")
        return
    result = pipeline.query(args.question)
    print(f"\nAnswer: {result['answer']}\n")
    if result["citations"]:
        print("Retrieved pages:")
        for c in result["citations"]:
            txt = " +text" if c.get("has_extracted_text") else ""
            print(f"  - {c['source']} page {c['page']} (score={c['score']}{txt})")


def cmd_chat(args, pipeline: RAGPipeline):
    if pipeline.page_count == 0:
        print("No documents indexed. Run 'ingest' first.")
        return
    print("Multi-Modal Document QA Chat (type 'quit' to exit)")
    print("  Dual-path: ColPali + pdfplumber → Gemini")
    print("-" * 50)
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            break
        if not question:
            continue
        result = pipeline.query(question)
        print(f"\nAssistant: {result['answer']}")
        if result["citations"]:
            pages = ", ".join(
                f"p.{c['page']}{'*' if c.get('has_extracted_text') else ''}"
                for c in result["citations"]
            )
            print(f"  [Retrieved: {pages}]  (* = has extracted text)")


def cmd_evaluate(args, pipeline: RAGPipeline):
    if pipeline.page_count == 0:
        print("No documents indexed. Run 'ingest' first.")
        return
    evaluator = RAGEvaluator(pipeline)
    results = evaluator.evaluate()
    evaluator.print_report(results)
    if args.output:
        evaluator.save_report(results, args.output)


def main():
    parser = argparse.ArgumentParser(
        description="Dual-Path Multi-Modal Document QA (ColPali + pdfplumber + Gemini)"
    )
    subparsers = parser.add_subparsers(dest="command")

    p_ingest = subparsers.add_parser("ingest", help="Ingest PDF documents")
    p_ingest.add_argument("files", nargs="+", help="PDF file paths")

    p_query = subparsers.add_parser("query", help="Ask a single question")
    p_query.add_argument("question", help="The question to ask")

    subparsers.add_parser("chat", help="Interactive chat mode")

    p_eval = subparsers.add_parser("evaluate", help="Run evaluation benchmark")
    p_eval.add_argument("--output", "-o", help="Save report to JSON file")

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        return

    pipeline = RAGPipeline()

    if args.command == "ingest":
        cmd_ingest(args, pipeline)
    elif args.command == "query":
        cmd_query(args, pipeline)
    elif args.command == "chat":
        cmd_chat(args, pipeline)
    elif args.command == "evaluate":
        cmd_evaluate(args, pipeline)


if __name__ == "__main__":
    main()
