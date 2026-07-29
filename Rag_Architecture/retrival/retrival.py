import os
import sys
from pinecone import Pinecone
from dataclasses import dataclass
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
load_dotenv()


@dataclass
class retrival_config:
    namespace:str = "__default__"
    top:int = 20
    include_metadata:bool = True
    embedding_model:str = "BAAI/bge-base-en-v1.5"
    score_threshold:float = 0.65
    final_top_k: int = 5

class retrival:
    def __init__(self,config:retrival_config = None):
        self.config = config or retrival_config()

        self.embedding = HuggingFaceEmbeddings(
            model_name = self.config.embedding_model
        )

        #keys
        pineconeapi = os.getenv("PINECONE_API_KEY")
        host = os.getenv("PINECONE_HOST")
        self.pc = Pinecone(api_key=pineconeapi)
        self.index = self.pc.Index(host=host)

    def retrival_search(self,query):
        query_vector = self.embedding.embed_query(query)

        search = self.index.query(
            namespace = self.config.namespace,
            vector = query_vector,
            top_k = self.config.top,
            include_metadata = True
        )

        filtered_matches = [
            match
            for match in search.matches
            if match.score >= self.config.score_threshold
        ]

        filtered_matches.sort(
            key=lambda x:x.score,
            reverse=True
        )

        return filtered_matches[:self.config.final_top_k]