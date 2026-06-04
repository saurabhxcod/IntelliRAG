# RAG Core with Retrieval
import os
from google import genai
import faiss
import numpy as np

class RAGSystem:
    def __init__(self):
        self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        self.llm_model = "models/gemini-flash-latest"
        self.embed_model = "models/gemini-embedding-001"
        self.chunks = []
        self.index = None
        self.conversation_memory = []

    def _embed(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        response = self.client.models.embed_content(
            model=self.embed_model,
            contents=texts,
            config={'task_type': 'RETRIEVAL_DOCUMENT'}
        )
        embeddings = [item.values for item in response.embeddings]
        return np.array(embeddings, dtype=np.float32)

    def ask(self, question):
        return "Stub response for query: " + question
