import os
import faiss
import numpy as np
import pickle
from typing import List, Any, Dict
from sentence_transformers import SentenceTransformer
from src.embedding import EmbeddingPipeline


class FaissVectorStore:
    def __init__(
        self,
        persist_dir: str = "faiss_store",
        embedding_model: str = "all-MiniLM-L6-v2",
        chunk_size: int = 1000,
        chunk_overlap: int = 200
    ):
        self.persist_dir = persist_dir
        os.makedirs(self.persist_dir, exist_ok=True)
        self.index = None
        self.metadata = []
        self.embedding_model = embedding_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.model = SentenceTransformer(embedding_model)
        print(f"[VECTORSTORE] Initialized with model: {embedding_model}")

    def build_from_documents(self, documents: List[Any]):
        print(f"[VECTORSTORE] Building index from {len(documents)} raw documents...")
        emb_pipeline = EmbeddingPipeline(
            model_name=self.embedding_model,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap
        )
        chunks = emb_pipeline.chunk_documents(documents)
        embeddings = emb_pipeline.embed_chunks(chunks)

        metadatas = []
        for chunk in chunks:
            metadatas.append({
                "text": chunk.page_content,
                "paper_title": chunk.metadata.get("paper_title", "unknown"),
                "page": chunk.metadata.get("page", -1),
                "source": chunk.metadata.get("source", "")
            })

        self.add_embeddings(np.array(embeddings).astype("float32"), metadatas)
        self.save()
        print(f"[VECTORSTORE] Index built and saved to {self.persist_dir}/")

    def add_embeddings(self, embeddings: np.ndarray, metadatas: List[Dict] = None):
        dim = embeddings.shape[1]
        if self.index is None:
            self.index = faiss.IndexFlatIP(dim)
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)
        if metadatas:
            self.metadata.extend(metadatas)
        print(f"[VECTORSTORE] Added {embeddings.shape[0]} vectors (dim={dim}) to index")

    def save(self):
        faiss_path = os.path.join(self.persist_dir, "faiss.index")
        meta_path = os.path.join(self.persist_dir, "metadata.pkl")
        faiss.write_index(self.index, faiss_path)
        with open(meta_path, "wb") as f:
            pickle.dump(self.metadata, f)
        print(f"[VECTORSTORE] Saved index ({self.index.ntotal} vectors) to {self.persist_dir}/")

    def load(self):
        faiss_path = os.path.join(self.persist_dir, "faiss.index")
        meta_path = os.path.join(self.persist_dir, "metadata.pkl")
        self.index = faiss.read_index(faiss_path)
        with open(meta_path, "rb") as f:
            self.metadata = pickle.load(f)
        print(f"[VECTORSTORE] Loaded index ({self.index.ntotal} vectors) from {self.persist_dir}/")

    def index_exists(self) -> bool:
        faiss_path = os.path.join(self.persist_dir, "faiss.index")
        meta_path = os.path.join(self.persist_dir, "metadata.pkl")
        return os.path.exists(faiss_path) and os.path.exists(meta_path)

    def search(self, query_embedding: np.ndarray, top_k: int = 10) -> List[Dict]:
        faiss.normalize_L2(query_embedding)
        D, I = self.index.search(query_embedding, top_k)
        results = []
        for score, idx in zip(D[0], I[0]):
            if idx < 0 or idx >= len(self.metadata):
                continue
            results.append({
                "index": int(idx),
                "similarity": round(float(score), 4),
                "text": self.metadata[idx]["text"],
                "paper_title": self.metadata[idx]["paper_title"],
                "page": self.metadata[idx]["page"]
            })
        return results

    def query(self, query_text: str, top_k: int = 10) -> List[Dict]:
        query_emb = self.model.encode([query_text]).astype("float32")
        return self.search(query_emb, top_k=top_k)


if __name__ == "__main__":
    from src.data_loader import load_research_papers
    docs = load_research_papers("pdfs")
    store = FaissVectorStore("faiss_store")
    store.build_from_documents(docs)
    results = store.query("credit card fraud detection techniques", top_k=3)
    for r in results:
        print(f"\n[Score: {r['similarity']}] Paper: {r['paper_title']}, Page: {r['page']}")
        print(f"  {r['text'][:150]}...")
