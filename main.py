import os
import json
import argparse
from src.rag_pipeline import RAGPipeline


def run_single_case(pipeline: RAGPipeline, case_path: str, output_path: str = None):
    print(f"[MAIN] Loading case from: {case_path}")
    with open(case_path, "r") as f:
        case = json.load(f)

    result = pipeline.run(case)

    print(f"\n{'='*60}")
    print("FINAL RAG RESULT:")
    print(result)

    if not output_path:
        case_filename = os.path.basename(case_path)
        result_filename = case_filename.replace("case_", "rag_result_").replace(".json", ".txt")
        output_path = os.path.join("outputs/rag_results", result_filename)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        f.write(result)
    print(f"\n[MAIN] Result saved to: {output_path}")

    return result


def run_batch(pipeline: RAGPipeline, cases_dir: str, output_dir: str, max_cases: int = None):
    return pipeline.run_batch(
        cases_dir=cases_dir,
        output_dir=output_dir,
        max_cases=max_cases
    )


def build_index_only(pipeline: RAGPipeline):
    print("[MAIN] Building FAISS index from research papers...")
    pipeline.initialize(force_rebuild=True)
    print("[MAIN] Index built successfully!")


def run_graph_case(
    case_path: str,
    pdf_dir: str = "pdfs",
    index_dir: str = "faiss_store",
    output_path: str = None
):
    from src.vectorstore import FaissVectorStore
    from src.data_loader import load_research_papers
    from src.graph.fraud_graph import build_fraud_graph

    print("[MAIN] Initializing vector store for graph mode...")
    vector_store = FaissVectorStore(persist_dir=index_dir)

    if vector_store.index_exists():
        vector_store.load()
        print(f"[MAIN] Loaded existing index ({vector_store.index.ntotal} vectors)")
    else:
        print("[MAIN] No index found — building from PDFs...")
        documents = load_research_papers(pdf_dir)
        vector_store.build_from_documents(documents)

    print("[MAIN] Building LangGraph fraud investigation graph...")
    app = build_fraud_graph(vector_store)

    print(f"[MAIN] Loading case from: {case_path}")
    with open(case_path, "r") as f:
        case = json.load(f)

    print(f"\n[MAIN] Running LangGraph workflow on {case.get('case_id', 'UNKNOWN')}...")
    final_state = app.invoke({"case": case})
    final_report = final_state["final_report"]

    print(f"\n{'='*60}")
    print("LANGGRAPH FRAUD INVESTIGATION REPORT:")
    print("="*60)
    print(final_report)

    if not output_path:
        case_filename = os.path.basename(case_path)
        result_filename = case_filename.replace("case_", "graph_result_").replace(".json", ".txt")
        output_path = os.path.join("outputs/rag_results", result_filename)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        f.write(final_report)

    print(f"\n[MAIN] Graph result saved to: {output_path}")
    return final_state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fraud Detection RAG + LangGraph Pipeline",
        formatter_class=argparse.RawTextHelpFormatter
    )

    parser.add_argument(
        "--mode",
        choices=["single", "batch", "build-index", "graph"],
        default="single",
        help=(
            "Run mode:\n"
            "  single      — original RAG pipeline on one case\n"
            "  batch       — original RAG pipeline on all cases in a directory\n"
            "  build-index — rebuild the FAISS index from PDFs\n"
            "  graph       — LangGraph multi-agent workflow on one case"
        )
    )

    parser.add_argument("--case",       default="outputs/cases/case_00001.json")
    parser.add_argument("--cases-dir",  default="outputs/cases")
    parser.add_argument("--output",     default=None)
    parser.add_argument("--output-dir", default="outputs/rag_results")
    parser.add_argument("--pdf-dir",    default="pdfs")
    parser.add_argument("--index-dir",  default="faiss_store")
    parser.add_argument("--max-cases",  type=int, default=None)
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--llm-model",  default="gpt-4o-mini")

    args = parser.parse_args()

    if args.mode == "graph":
        run_graph_case(
            case_path=args.case,
            pdf_dir=args.pdf_dir,
            index_dir=args.index_dir,
            output_path=args.output
        )
    else:
        pipeline = RAGPipeline(
            pdf_dir=args.pdf_dir,
            index_dir=args.index_dir,
            llm_model=args.llm_model
        )
        pipeline.initialize(force_rebuild=args.force_rebuild)

        if args.mode == "single":
            run_single_case(pipeline, args.case, args.output)
        elif args.mode == "batch":
            run_batch(pipeline, args.cases_dir, args.output_dir, args.max_cases)
        elif args.mode == "build-index":
            build_index_only(pipeline)
