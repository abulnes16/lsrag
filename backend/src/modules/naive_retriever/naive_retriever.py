import os
import uuid
import ollama
import numpy as np
from typing import List, Dict
from nano_vectordb import NanoVectorDB

from prompts import GENERATION, build_naive_messages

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
        """Embeds query and retrieves top K chunks from NanoVectorDB."""
        response = await self.client.embed(model=self.embed_model, input=query, truncate=True)
        query_embedding = np.array(response['embeddings'][0])
        
        results = self.vdb.query(query_embedding, top_k=top_k)
        chunks = []
        for res in results:
            chunks.append({
                "id": str(res.get("__id__", "")),
                "text": res.get("text", ""),
                "source": res.get("source") or res.get("file_path") or res.get("file"),
                "heading": res.get("heading"),
            })
        return chunks

    async def generate(self, chunks: List[Dict], query: str) -> str:
        """Generates the final answer using Ollama. The question is sent once, as the user message."""
        response = await self.client.chat(
            model=self.llm_model,
            messages=build_naive_messages(chunks, query),
            options=GENERATION.ollama_options(),
        )
        return response['message']['content']

    async def batch_search(self, query_list: List[str], num: int = 5) -> List[List[Dict]]:
        """Compatible interface with LightRAGService."""
        batch_results = []
        for query in query_list:
            chunks = await self.retrieve(query, top_k=num)
            answer = await self.generate(chunks, query)
            
            batch_results.append([{
                "id": "naive_rag_phi3",
                "contents": answer,
                "contexts": [chunk["text"] for chunk in chunks],
            }])
        return batch_results

    async def search(self, query: str, num: int = 5) -> List[Dict]:
        """Compatible interface with LightRAGService."""
        results = await self.batch_search([query], num)
        return results[0]
