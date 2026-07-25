import os
import sys
from dataclasses import dataclass
from pydantic import BaseModel, Field
from typing import Literal
from langchain_groq import ChatGroq
from Rag_Architecture.retrival.retrival import retrival


class agentdecision(BaseModel):
    llm_query: str = Field(
        description="Query to send to the LLM."
    )
    grade: Literal["rewrite", "generate"] = Field(
        description="Whether to rewrite the query or generate the answer."
    )

class agents:
    def __init__(self):
        self.model = ChatGroq(model = "llama-3.3-70b-versatile")
        self.retrival = retrival()
        self.evaluator = self.model.with_structured_output(agentdecision)

    def query_decision(self,user_query):
        result = self.retrival.retrival_search(query=user_query)
        top_match = result[0]
        chunk_text = top_match.metadata["text"]
        msg = self.evaluator.invoke(f"does the chunk retrived: {chunk_text} answer the following user question {user_query}")
        return msg.grade



    def decision_agent_a(self,user_query):
        """decision node decide wether the chunks retrived are relevent with respect to question or not and decide wether to generate or rewrite the user question"""
        result = self.retrival.retrival_search(query=user_query)
        top_match = result[0]
        return top_match


if __name__ == "__main__":
    agent = agents()
    bur = agent.query_decision(user_query="Signals at Station Stops. ")
    print(bur)