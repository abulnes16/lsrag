import os
import uuid
import ollama
import numpy as np
from typing import List, Dict
from nano_vectordb import NanoVectorDB

class NaiveRAGService:
    """
    Standalone Naive RAG Service for baseline comparison.
    Uses official Ollama library and NanoVectorDB.
    """
    def __init__(self, config: dict):
        base_data_path = os.getenv("DATA_PATH", "/app/data")
        self.working_dir = config.get("working_dir", os.path.join(base_data_path, "naive_data"))
        
        if not os.path.exists(self.working_dir):
            os.makedirs(self.working_dir)
            
        self.db_path = os.path.join(self.working_dir, "nano_vectordb.json")
        self.llm_model = config.get("llm_model", "phi3:mini")
        self.embed_model = config.get("embed_model", "mxbai-embed-large")
        self.embed_dim = config.get("embed_dim", 1024)
        
        self.chunk_size = config.get("chunk_size", 300)
        self.chunk_overlap = config.get("chunk_overlap", 50)
        # Benchmarks pass a seed. The app omits it and keeps Ollama's default sampling.
        self.seed = config.get("seed")
        
        # Initialize VectorDB
        self.vdb = NanoVectorDB(self.embed_dim, storage_file=self.db_path)
        
        # Determine host for Ollama client based on env (defaults to localhost outside docker)
        ollama_host = os.getenv("OLLAMA_HOST", "http://host.docker.internal:11434")
        self.client = ollama.AsyncClient(host=ollama_host)
        
    def chunk_text(self, text: str) -> List[str]:
        """Simple word-based chunking mimicking LightRAG's parameters."""
        words = text.split()
        chunks = []
        i = 0
        while i < len(words):
            chunk = " ".join(words[i:i + self.chunk_size])
            chunks.append(chunk)
            i += (self.chunk_size - self.chunk_overlap)
        return chunks

    async def initialize(self, texts: List[str], force: bool = False):
        """Chunks texts, computes embeddings, and stores in NanoVectorDB."""
        if len(self.vdb) > 0 and not force:
            print(f"[NaiveRAG] Database already contains {len(self.vdb)} records. Skipping initialization. (Delete the database file {self.db_path} to force re-initialization)")
            return
            
        print(f"[NaiveRAG] Initializing with {len(texts)} documents...")
        all_chunks = []
        for text in texts:
            all_chunks.extend(self.chunk_text(text))
            
        print(f"[NaiveRAG] Created {len(all_chunks)} chunks. Computing embeddings...")
        
        upserts = []
        for i, chunk in enumerate(all_chunks):
            response = await self.client.embed(model=self.embed_model, input=chunk, truncate=True)
            embedding = np.array(response['embeddings'][0])
            
            upserts.append({
                "__id__": str(uuid.uuid4()),
                "__vector__": embedding,
                "text": chunk
            })
            
            print(f"[NaiveRAG] Chunk {i+1}/{len(all_chunks)} embedded.")
            if (i + 1) % 100 == 0:
                print(f"[NaiveRAG] Embedded {i+1}/{len(all_chunks)} chunks...")
                
        # Upsert in bulk to NanoVectorDB
        self.vdb.upsert(upserts)
        self.vdb.save()
        print(f"[NaiveRAG] Initialization complete. Stored {len(upserts)} chunks in NanoVectorDB.")

    async def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        """Embeds query and retrieves top K chunks from NanoVectorDB.

        Chunk ids already stored at ingest are returned when the vector row
        has them. Doc ids are included only if a row already carries one;
        this does not change how documents are ingested.
        """
        response = await self.client.embed(model=self.embed_model, input=query, truncate=True)
        query_embedding = np.array(response['embeddings'][0])
        
        results = self.vdb.query(query_embedding, top_k=top_k)
        
        retrieved = []
        for res in results:
            text = res.get("text", "")
            retrieved.append({
                "content": text,
                "chunk_id": res.get("chunk_id") or res.get("__id__"),
                "doc_id": res.get("doc_id") or res.get("full_doc_id") or res.get("document_id"),
                "file_path": res.get("file_path"),
            })
        return retrieved

    async def generate(self, contexts: List[str], query: str) -> str:
        """Generates the final answer using Ollama API directly."""
        context_str = "\n\n".join(contexts)
        prompt = f"""
        You are a helpful assistant answering questions based strictly on the provided context.
        Context:
        {context_str}
        Question: {query}
        """
        
        chat_kwargs = {
            "model": self.llm_model,
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": query},
            ],
        }
        if self.seed is not None:
            chat_kwargs["options"] = {"seed": self.seed}
        response = await self.client.chat(**chat_kwargs)
        return response['message']['content']

    async def batch_search(self, query_list: List[str], num: int = 5) -> List[List[Dict]]:
        """Compatible interface with LightRAGService."""
        batch_results = []
        for query in query_list:
            retrieved = await self.retrieve(query, top_k=num)
            contexts = [item["content"] for item in retrieved if item.get("content")]
            answer = await self.generate(contexts, query)
            
            batch_results.append([{
                "id": "naive_rag_phi3",
                "contents": answer,
                "contexts": contexts,
                "retrieved_chunks": retrieved,
            }])
        return batch_results

    async def search(self, query: str, num: int = 5) -> List[Dict]:
        """Compatible interface with LightRAGService."""
        results = await self.batch_search([query], num)
        return results[0]
