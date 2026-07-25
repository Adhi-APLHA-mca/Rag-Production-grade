import os
import sys
from dataclasses import dataclass
from dotenv import load_dotenv
from pinecone import Pinecone , ServerlessSpec
from src.exception import custom_exception
from src.Data_Ingestion_Pipeline.Components.Source_Processing import PdfConnector
from src.Data_Ingestion_Pipeline.Components.Layer_Processing import LayerProcessing
from src.Data_Ingestion_Pipeline.Components.Embedding_Processing import Embedding

load_dotenv()

@dataclass
class PineconeConfig:
    index_name:str = "rag-project-index"
    dimension:int = 384
    metric:str = "cosine"
    cloud:str = "aws"
    region:str = "us-east-1"
    batch_size:int = 50

class database_push:
    def __init__(self, config:PineconeConfig = None):
        try:
            self.config = config or PineconeConfig()
            api_key = os.getenv("PINECONE_API_KEY")
            self.pc = Pinecone(api_key=api_key)

            existing_indexes = [idx["name"] for idx in self.pc.list_indexes()]

            if self.config.index_name not in existing_indexes:
                self.pc.create_index(
                    name = self.config.index_name,
                    dimension=self.config.dimension,
                    metric=self.config.metric,
                    spec=ServerlessSpec(
                        cloud=self.config.cloud,
                        region=self.config.region
                    )
                )
            
            self.index = self.pc.Index(self.config.index_name)

        except Exception as e:
            raise custom_exception(e,sys)
        
    def build_record(self,item,record_id):
        try:
            metadata = dict(item["metadata"])
            metadata["text"] = item["chunk_text"]
            
            return {
                "id": record_id,
                "values": item["embeddings"],
                "metadata":metadata
            }
        
        except Exception as e:
            raise custom_exception(e,sys)
        
    def run(self, embedder:Embedding , chunker:LayerProcessing , pdf_connector: PdfConnector):
        try:
            batch = []
            counter = 0

            for item in embedder.run(chunker, pdf_connector):
                record_id = f"{item['metadata']['document']}-{item['metadata']['chunk_id']}"
                record = self.build_record(item, record_id)
                batch.append(record)
                counter += 1

                if len(batch) >= self.config.batch_size:
                    self.index.upsert(vectors=batch)
                    print(f"upserted final batch -> total: {counter}")
                    batch = []

            if batch:
                self.index.upsert(vectors=batch)
                print(f"upserted final batch -> total: {counter}")


        except Exception as e:
            raise custom_exception(e,sys)
        
if __name__ == "__main__":
    connector = PdfConnector(folder_path="Raw_data")
    chunker = LayerProcessing()
    embedder = Embedding()
    pinecone_push = database_push()

    pinecone_push.run(embedder, chunker, connector)