# RAG Core Skeleton
import os
from google import genai

class RAGSystem:
    def __init__(self):
        self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        self.llm_model = "models/gemini-flash-latest"
        self.embed_model = "models/gemini-embedding-001"
        self.chunks = []
        self.index = None
        self.conversation_memory = []
