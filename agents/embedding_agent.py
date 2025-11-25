# agents/embedding_agent.py

import google.generativeai as genai

class EmbeddingAgent:
    """
    Embedding agent using Google PaLM2 / Gemini embeddings instead of OpenAI.
    """

    def __init__(self, api_key: str):
        genai.configure(api_key=api_key)
        self.model = "models/embedding-001"  # Google embedding model

    def embed(self, text: str):
        """
        Create a vector embedding for text using Google embeddings.
        """
        result = genai.embed_content(
            model=self.model,
            content=text
        )
        return result['embedding']
