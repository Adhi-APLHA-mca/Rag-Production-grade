import sys
import os
import json
import uuid
from dataclasses import dataclass, field
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from src.Data_Ingestion_Pipeline.Components.Source_Processing import PdfConnector, SourceProcessingConfig
from src.exception import custom_exception

@dataclass
class LayerProcessingconfig:
    headers_to_split_on: list = field(default_factory=lambda:[
        ("#", "header_1"),
        ("##", "header_2"),
        ("###", "header_3"),
    ])

class LayerProcessing:
    def __init__(self,config:LayerProcessingconfig = None):
        try:
            self.config = config or LayerProcessingconfig()

            self.header_splitter = MarkdownHeaderTextSplitter(
                headers_to_split_on=self.config.headers_to_split_on,
                strip_headers=False
            )

            self.size_splitter = RecursiveCharacterTextSplitter(
                chunk_size=3000,
                chunk_overlap=200,
            )

        except Exception as e:
            raise custom_exception(e,sys)
        
    def get_topic_section(self,header_metadata):
        try:
            topic = (
                header_metadata.get("header_3")
                or header_metadata.get("header_2")
                or header_metadata.get("header_1")
                or "unknown"
            )

            section = (
                header_metadata.get("header_3")
                or header_metadata.get("header_2")
                or header_metadata.get("header_1")
                or "unknown"
            )

            return topic , section

        except Exception as e:
            raise custom_exception(e,sys)
        
    def chunk_document(self,document):
        try:
            content = document["content"]
            source_metadata = document['metadata']

            document_name = source_metadata.get("file_name")
            source_name = source_metadata.get("file_type")

            header_chunk = self.header_splitter.split_text(content)

            idx = 0
            for idx, header_chunk in enumerate(header_chunk):
                topic_name, section_name = self.get_topic_section(header_chunk.metadata)
                
                if len(header_chunk.page_content) > 3000:
                    sub_pieces = self.size_splitter.split_text(header_chunk.page_content)
                else:
                    sub_pieces = [header_chunk.page_content]

                for piece in sub_pieces:
                    chunk_record = {
                        "chunk_text": piece,
                        "metadata": {
                            "document": document_name,
                            "section": section_name,
                            "source": source_name,
                            "topic": topic_name,
                            "chunk_id": idx
                        }
                    }
                    idx += 1
                    yield chunk_record

        except Exception as e:
            raise custom_exception(e,sys)
        
    def run(self,pdf_connector:PdfConnector):
        try:
            for pdf_path in pdf_connector.pdf_yield():
                print(f"processing : {pdf_path.name}")
                document = pdf_connector.pdf_parser(pdf_path)

                for chunk in self.chunk_document(document):
                    yield chunk
        except Exception as e:
            raise custom_exception(e, sys)
        
if __name__ == "__main__":
    connector = PdfConnector(folder_path="Raw_data")
    chunker = LayerProcessing()

    for chunk in chunker.run(connector):
        print(f"\n--- chunk_id {chunk['metadata']['chunk_id']} ---")
        print(chunk["chunk_text"][:150], "...")
        print("metadata:", chunk["metadata"])