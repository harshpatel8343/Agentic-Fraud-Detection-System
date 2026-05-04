from typing import Dict, Any, Callable
from src.graph.state import FraudGraphState
from src.query_generator import generate_queries
from src.retriever import retrieve_chunks
from src.vectorstore import FaissVectorStore


def make_research_agent(vector_store: FaissVectorStore) -> Callable:
    def research_agent_node(state: FraudGraphState) -> Dict[str, Any]:
        print("\n[RESEARCH AGENT] Generating queries and retrieving research context...")

        case = state["case"]
        queries = generate_queries(case)

        raw_chunks = retrieve_chunks(
            vector_store=vector_store,
            queries=queries,
            top_k_per_query=8,
            final_top_k=6
        )

        research_context = [
            {
                "text":            chunk["text"],
                "source":          chunk.get("paper_title", "unknown"),
                "page":            chunk.get("page", 0),
                "relevance_score": chunk.get("relevance_score", 0.0)
            }
            for chunk in raw_chunks
        ]

        print(f"[RESEARCH AGENT] Retrieved {len(research_context)} research chunks")
        return {"research_context": research_context}

    return research_agent_node
