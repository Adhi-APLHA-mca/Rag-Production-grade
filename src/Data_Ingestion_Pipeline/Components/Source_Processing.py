# this file is responsible for getting data from diffrent sources and directly save into one single source for further operations
import os
import sys
import hashlib
import json
from pathlib import Path
from typing import List
from datetime import datetime
from typing import Optional
from dataclasses import dataclass , field
from docling.document_converter import DocumentConverter
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.datamodel.base_models import InputFormat
from src.exception import custom_exception
from pypdf import PdfReader
import gc


#file metadata holder
@dataclass
class SourceProcessingConfig:
    output_folder: str = "Standardise_output"
    output_filename: str = "Unified_output.jsonl"
    checkpoint_folder: str = "Checkpointer_folder"
    checkpoint_filename: str = "pdf_checkpoint.json"

    @property
    def output_file(self):
        return os.path.join(self.output_folder, self.output_filename)

    @property
    def checkpoint_file(self):
        return os.path.join(self.checkpoint_folder, self.checkpoint_filename)


class PdfConnector:
    def __init__(self, folder_path, config: SourceProcessingConfig = None):
        self.folder_path = folder_path
        self.config = config or SourceProcessingConfig()

        os.makedirs(self.config.output_folder, exist_ok=True)
        os.makedirs(self.config.checkpoint_folder, exist_ok=True)

        self.output_file = self.config.output_file
        self.checkpoint_file = self.config.checkpoint_file

        pipeline_options = PdfPipelineOptions()
        pipeline_options.do_ocr = False
        pipeline_options.do_table_structure = False

        self.converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
            }
        )

        self.processed_file = self.load_checkpoint()

    def get_page_count(self,file_path):
        reader = PdfReader(str(file_path))
        return len(reader.pages)

    def load_checkpoint(self):
        try:
            checkpoint_path = Path(self.checkpoint_file)
            if checkpoint_path.exists():
                with open(checkpoint_path,"r",encoding="utf-8") as f:
                    data = json.load(f)
                    return set(data.get("processed_file",[]))
            return set()
        
        except Exception as e:
            raise custom_exception(e,sys)
        

    def update_checkpoint(self,file_path):
        try:
            self.processed_file.add(str(file_path))
            with open(self.checkpoint_file, "w" , encoding="utf-8") as f:
                json.dump({"processed_file":list(self.processed_file)},f,indent=2)
    
        except Exception as e:
            raise custom_exception

    def pdf_yield(self):
        try:
            """
            Yields one pdf file at a time
            """
        
            folder = Path(self.folder_path)

            for pdf_file in folder.rglob("*.pdf"):
                if str(pdf_file) in self.processed_file:
                    print(f"skipping (already processed): {pdf_file.name}")
                    continue
                yield pdf_file

        except Exception as e:
            raise custom_exception(e,sys)


    def pdf_parser_batched(self, file_path, batch_size=20):
        """
        Bade PDFs ko chhote page-batches mein process karta hai,
        taaki poori PDF ek saath memory mein na aaye
        """
        total_pages = self.get_page_count(file_path)
        all_markdown = []

        for start_page in range(1, total_pages + 1, batch_size):
            end_page = min(start_page + batch_size - 1, total_pages)
            print(f"  processing pages {start_page}-{end_page} of {total_pages}")

            try:
                result = self.converter.convert(
                    str(file_path),
                    page_range=(start_page, end_page)
                )
                all_markdown.append(result.document.export_to_markdown())

                # ✅ memory clear karo har batch ke baad
                del result
                gc.collect()

            except Exception as e:
                print(f"  ⚠️ batch {start_page}-{end_page} failed, skipping: {e}")
                continue   # ek batch fail ho bhi jaye, poora process nahi rukega

        return "\n\n".join(all_markdown)

    def pdf_parser(self, file_path):
        try:
            """
            function responsible for pdf parser using docling
            """
            result = self.converter.convert(str(file_path))

            document = {
                "content":result.document.export_to_markdown(),
                "metadata":{
                    "file_name":file_path.name,
                    "file_type":"pdf",
                    "file_path":str(file_path)
                }
            }

            with open(self.output_file,"a",encoding="utf-8") as f:
                f.write(json.dumps(document, ensure_ascii=False)+ "\n")

            self.update_checkpoint(file_path)

            return document
        
        except Exception as e:
            raise custom_exception(e,sys)
        
    def run(self):
        try:
            """
            To run complete flow
            """
            for pdf_path in self.pdf_yield():
                print(f"processing:{pdf_path.name}")
                self.pdf_parser_batched(pdf_path)
        
        except Exception as e:
            raise custom_exception(e,sys)
        

if __name__ == "__main__":
    connector = PdfConnector(folder_path="Raw_data")
    connector.run()