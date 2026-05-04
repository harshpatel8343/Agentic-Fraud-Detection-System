from typing import List, Dict
from src.vectorstore import FaissVectorStore


RELEVANCE_KEYWORDS = [
    "fraud", "anomaly", "detection", "transaction", "velocity",
    "amount", "spending", "distance", "geolocation", "timing",
    "feature importance", "risk", "alert", "suspicious", "prevention",
    "machine learning", "classifier", "false positive", "precision",
    "recall", "card-not-present", "authentication"
]


def retrieve_chunks(
    vector_store: FaissVectorStore,
    queries: List[Dict],
    top_k_per_query: int = 8,
    final_top_k: int = 6
) -> List[Dict]:
    raw_results = []
    for q in queries:
        hits = vector_store.query(q["query"], top_k=top_k_per_query)
        for hit in hits:
            hit["source_query_type"] = q["type"]
            hit["source_rule"] = q["source_rule"]
        raw_results.extend(hits)

    print(f"[RETRIEVER] Raw results from all queries: {len(raw_results)} chunks")

    seen = {}
    for result in raw_results:
        idx = result["index"]
        if idx not in seen or result["similarity"] > seen[idx]["similarity"]:
            seen[idx] = result

    unique_results = list(seen.values())
    print(f"[RETRIEVER] After deduplication: {len(unique_results)} unique chunks")

    for result in unique_results:
        result["relevance_score"] = compute_relevance_score(result)

    unique_results.sort(key=lambda x: x["relevance_score"], reverse=True)
    top_results = unique_results[:final_top_k]
    print(f"[RETRIEVER] Final top {final_top_k} chunks selected")

    for i, r in enumerate(top_results, 1):
        print(f"  [{i}] Score: {r['relevance_score']:.3f} | "
              f"Paper: {r['paper_title']} | Page: {r['page']} | "
              f"Sim: {r['similarity']}")

    return top_results


def compute_relevance_score(result: Dict) -> float:
    similarity = result.get("similarity", 0)
    text_lower = result.get("text", "").lower()
    keyword_hits = sum(1 for kw in RELEVANCE_KEYWORDS if kw in text_lower)
    keyword_boost = min(keyword_hits / 10.0, 1.0)

    query_type = result.get("source_query_type", "base")
    if query_type == "rule_specific":
        query_type_boost = 1.0
    elif query_type == "composite":
        query_type_boost = 0.8
    else:
        query_type_boost = 0.5

    return round((0.6 * similarity) + (0.3 * keyword_boost) + (0.1 * query_type_boost), 4)


if __name__ == "__main__":
    import json
    from src.query_generator import generate_queries

    store = FaissVectorStore("faiss_store")
    store.load()

    with open("outputs/cases/case_00001.json", "r") as f:
        case = json.load(f)

    queries = generate_queries(case)
    top_chunks = retrieve_chunks(store, queries, top_k_per_query=8, final_top_k=6)

    print(f"\n{'='*60}")
    for i, chunk in enumerate(top_chunks, 1):
        print(f"\n[Chunk {i}] Paper: {chunk['paper_title']}, Page: {chunk['page']}")
        print(f"  Relevance: {chunk['relevance_score']:.3f}")
        print(f"  Text: {chunk['text'][:200]}...")
