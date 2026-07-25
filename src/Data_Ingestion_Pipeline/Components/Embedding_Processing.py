import os
import sys
from dataclasses import dataclass
from langchain_huggingface import HuggingFaceEmbeddings
from src.exception import custom_exception
from src.Data_Ingestion_Pipeline.Components.Source_Processing import PdfConnector
from src.Data_Ingestion_Pipeline.Components.Layer_Processing import LayerProcessing

@dataclass
class Embeddingconfig:
    embedding_model:str = "sentence-transformers/all-MiniLM-L6-v2"

class Embedding:
    def __init__(self,config: Embeddingconfig = None):
        try:
            self.config = config or Embeddingconfig()

            self.embedding_model = HuggingFaceEmbeddings(
                model_name = self.config.embedding_model
            )
        except Exception as e:
            raise custom_exception(e,sys)
        
    def embed_text(self,text):
        try:
            vector = self.embedding_model.embed_query(text)
            return vector
        
        except Exception as e:
            raise custom_exception(e,sys)
        
    def run(self,chunker: LayerProcessing, pdf_connector: PdfConnector):
        try:
            for chunk in chunker.run(pdf_connector):
                embedding_vector = self.embed_text(chunk["chunk_text"])

                yield {
                    "chunk_text":chunk["chunk_text"],
                    "metadata":chunk["metadata"],
                    "embeddings":embedding_vector
                }

        except Exception as e:
            raise custom_exception(e,sys)

if __name__ == "__main__":
    connector = PdfConnector(folder_path="Raw_data")
    chunker = LayerProcessing()
    embedder = Embedding()

    for item in embedder.run(chunker, connector):
        print(f"chunk_id {item['metadata']['chunk_id']} -> embedding size: {len(item['embeddings'])}")



#file process(psuedo code)
#first class -> dataclass(config)
#second class -> main code
#1def -> __init__ as config
#2def -> embeded text -> vector
#3def -> run the process

