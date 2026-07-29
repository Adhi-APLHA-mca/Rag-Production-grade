from pydantic import BaseModel, Field
from typing import List, Optional


class Queryrequest(BaseModel):
    query:str

class Queryrewrite(BaseModel):
    answer: str
    guard_category: Optional[str] = None
    grade: Optional[str] = None
    rewrite_count: int = 0
    retrieved_chunk: Optional[str] = None