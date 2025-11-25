# agents/vector_agent.py

import faiss
import json
import numpy as np
import os

class VectorStoreAgent:

    def __init__(self, index_path, meta_path, dim=3072):
        self.index_path = index_path
        self.meta_path = meta_path
        self.dim = dim

        if os.path.exists(index_path):
            self.index = faiss.read_index(index_path)
            with open(meta_path, "r") as f:
                self.metadata = json.load(f)
        else:
            self.index = faiss.IndexFlatL2(dim)
            self.metadata = []

    def add(self, embedding, payload):
        """Add embedding + metadata."""
        vector = np.array(embedding).astype("float32").reshape(1, -1)
        self.index.add(vector)
        self.metadata.append(payload)

    def save(self):
        faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, "w") as f:
            json.dump(self.metadata, f, indent=2)

    def search(self, query_vec, k=5):
        query_vec = np.array(query_vec).astype("float32").reshape(1, -1)
        distances, indices = self.index.search(query_vec, k)
        results = []
        for i in indices[0]:
            if i < len(self.metadata):
                results.append(self.metadata[i])
        return results
