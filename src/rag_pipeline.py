import os
import json
from typing import Dict, List
from src.data_loader import load_research_papers
from src.vectorstore import FaissVectorStore
from src.query_generator import generate_queries
from src.retriever import retrieve_chunks
from src.prompt_builder import build_prompt
from src.llm_reviewer import call_llm


class RAGPipeline:
    def __init__(
        self,
        pdf_dir: str = "pdfs",
        index_dir: str = "faiss_store",
        embedding_model: str = "all-MiniLM-L6-v2",
        llm_model: str = "gpt-4o-mini",
        top_k_per_query: int = 8,
        final_top_k: int = 6
    ):
        self.pdf_dir = pdf_dir
        self.index_dir = index_dir
        self.embedding_model = embedding_model
        self.llm_model = llm_model
        self.top_k_per_query = top_k_per_query
        self.final_top_k = final_top_k
        self.vector_store = None

        print(f"[PIPELINE] Created RAG pipeline")
        print(f"  PDF dir: {pdf_dir}")
        print(f"  Index dir: {index_dir}")
        print(f"  Embedding model: {embedding_model}")
        print(f"  LLM model: {llm_model}")

    def initialize(self, force_rebuild: bool = False):
        self.vector_store = FaissVectorStore(
            persist_dir=self.index_dir,
            embedding_model=self.embedding_model
        )

        if self.vector_store.index_exists() and not force_rebuild:
            print("[PIPELINE] Found existing index, loading from disk...")
            self.vector_store.load()
        else:
            print("[PIPELINE] No existing index found (or force_rebuild=True)")
            print("[PIPELINE] Loading research papers and building index...")
            documents = load_research_papers(self.pdf_dir)
            self.vector_store.build_from_documents(documents)

        print(f"[PIPELINE] Ready! Index has {self.vector_store.index.ntotal} vectors")

    def run(self, case: Dict) -> str:
        case_id = case.get("case_id", "UNKNOWN")
        print(f"\n{'='*60}")
        print(f"[PIPELINE] Processing {case_id}")
        print(f"{'='*60}")

        print("\n[PIPELINE] Step 1: Generating retrieval queries...")
        queries = generate_queries(case)

        print("\n[PIPELINE] Step 2: Retrieving and reranking chunks...")
        top_chunks = retrieve_chunks(
            vector_store=self.vector_store,
            queries=queries,
            top_k_per_query=self.top_k_per_query,
            final_top_k=self.final_top_k
        )

        print("\n[PIPELINE] Step 3: Building LLM prompt...")
        prompt = build_prompt(case, top_chunks)

        print("\n[PIPELINE] Step 4: Calling LLM for case summary...")
        result = call_llm(prompt, model=self.llm_model)

        print(f"\n[PIPELINE] Completed {case_id}")
        return result

    def run_batch(
        self,
        cases_dir: str = "outputs/cases",
        output_dir: str = "outputs/rag_results",
        max_cases: int = None
    ) -> List[str]:
        os.makedirs(output_dir, exist_ok=True)

        case_files = sorted([
            f for f in os.listdir(cases_dir)
            if f.startswith("case_") and f.endswith(".json")
        ])

        if max_cases is not None:
            case_files = case_files[:max_cases]

        print(f"[PIPELINE] Running batch on {len(case_files)} cases")
        print(f"[PIPELINE] Output will be saved to {output_dir}/")

        results = []
        for i, filename in enumerate(case_files, 1):
            case_path = os.path.join(cases_dir, filename)
            with open(case_path, "r") as f:
                case = json.load(f)

            print(f"\n[PIPELINE] ── Case {i}/{len(case_files)}: {filename} ──")

            try:
                result = self.run(case)
                results.append(result)

                result_filename = filename.replace("case_", "rag_result_").replace(".json", ".txt")
                result_path = os.path.join(output_dir, result_filename)
                with open(result_path, "w") as f:
                    f.write(result)

                print(f"[PIPELINE] Saved result to {result_path}")

            except Exception as e:
                print(f"[PIPELINE] ERROR processing {filename}: {e}")
                results.append(f"ERROR: {case.get('case_id')} — {str(e)}")

        batch_path = os.path.join(output_dir, "all_rag_results.txt")
        with open(batch_path, "w") as f:
            for result in results:
                f.write(result + "\n" + "="*60 + "\n")

        print(f"\n[PIPELINE] Batch complete! {len(results)} results saved")
        print(f"[PIPELINE] Batch file: {batch_path}")

        return results


if __name__ == "__main__":
    pipeline = RAGPipeline(pdf_dir="pdfs", index_dir="faiss_store")
    pipeline.initialize()

    with open("outputs/cases/case_00001.json", "r") as f:
        case = json.load(f)

    result = pipeline.run(case)

    print(f"\n{'='*60}")
    print("FINAL RESULT:")
    print(result)
