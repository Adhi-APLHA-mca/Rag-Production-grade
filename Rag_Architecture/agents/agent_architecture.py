import os
import sys
from dataclasses import dataclass
from pydantic import BaseModel, Field
from typing import TypedDict, Optional
from typing import Literal
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END
from Rag_Architecture.retrival.retrival import retrival
from Rag_Architecture.guardrails.guardrails import Guardrails

class RewriteQuery(BaseModel):
    llm_query:str

class agentdecision(BaseModel):
    llm_query: str = Field(
        description="Query to send to the LLM."
    )
    grade: Literal["rewrite", "generate"] = Field(
        description="Whether to rewrite the query or generate the answer."
    )

class Ragstate(TypedDict):
    user_query: str          
    current_query: str       
    retrieved_chunk: Optional[str]
    grade: Optional[str]
    rewrite_count: int
    answer: Optional[str]
    guard_category: Optional[str]
    guard_message: Optional[str]

MAX_REWRITES = 2

class agents:
    def __init__(self):
        self.model = ChatGroq(model="llama-3.3-70b-versatile")
        self.retrival = retrival()
        self.guardrails = Guardrails()
        self.evaluator = self.model.with_structured_output(agentdecision)
        self.rewritequery = self.model.with_structured_output(RewriteQuery)
        self.graph = self._build_graph()

    def guardrail_node(self, state: Ragstate) -> Ragstate:
        decision = self.guardrails.check(state["user_query"])
        print(f"[guardrail] category={decision.category}")
        if decision.category != "valid":
            return {"guard_category": decision.category, "guard_message": decision.reply, "answer": decision.reply}
        return {"guard_category": "valid"}

    def route_after_guardrail(self, state: Ragstate) -> str:
        if state["guard_category"] == "valid":
            return "retrieve"
        return "blocked"

    def blocked_node(self, state: Ragstate) -> Ragstate:
        # system-message style pop, printed here — swap for your actual UI/log hook
        print(f"[SYSTEM] Guardrail triggered: {state['guard_category']} — {state['guard_message']}")
        return {"answer": state["guard_message"]}

    def retrive_node(self,state:Ragstate) -> Ragstate:
        result = self.retrival.retrival_search(query=state["current_query"])
        chunk_text = result[0].metadata["text"] if result else ""
        return {"retrieved_chunk":chunk_text}

    def grade_node(self,state:Ragstate)->Ragstate:
        if not state["retrieved_chunk"]:
            return{"grade":"rewrite"}
        msg = self.evaluator.invoke(
            f"Chunk retrieved: {state['retrieved_chunk']}. "
            f"Does it answer the following user question: {state['user_query']}? "
            f"Set grade='generate' if yes, grade='rewrite' if no."
        )

        return {"grade":msg.grade}

    def rewrite_node(self,state: Ragstate) -> Ragstate:
        prompt = (
            "You are an expert at rewriting user questions for retrieval-augmented search. "
            "Rewrite the query so it is clearer, more specific, and more likely to retrieve "
            "the most relevant information from a document store. Preserve the user's intent, "
            "remove ambiguity, and use concise, keyword-rich wording. "
            f"Original user query: {state['user_query']}. "
            f"Previous attempt: {state['current_query']}"
        )
        result = self.rewritequery.invoke(prompt)
        return {
            "current_query":result.llm_query,
            "rewrite_count":state["rewrite_count"] + 1,
        }
    
    def generate_node(self, state: Ragstate) -> Ragstate:
        response = self.model.invoke(
            f"if you dont find any answers in the context, say 'Sorry iam not aware of the topic', do feedback if you have any issues. strictly do not hallucinate. "
            f"You are a helpful assistant. Using ONLY the context below, respond to the user's request. "
            f"If the request is a topic rather than a question, explain that topic based on the context. "
            f"Do not ask the user for clarification — just answer directly from the context.\n\n"
            f"Context:\n{state['retrieved_chunk']}\n\n"
            f"User request: {state['user_query']}"
        )
        return {"answer": response.content}

    def route_after_grade(self, state: Ragstate) -> str:
        if state["grade"] == "generate":
            return "generate"
        if state["rewrite_count"] >= MAX_REWRITES:
            return "generate"
        return "rewrite"

    def _build_graph(self):
        g = StateGraph(Ragstate)
        g.add_node("guardrail", self.guardrail_node)     
        g.add_node("blocked", self.blocked_node)
        g.add_node("retrieve", self.retrive_node)
        g.add_node("grade", self.grade_node)
        g.add_node("rewrite", self.rewrite_node)
        g.add_node("generate", self.generate_node)

        g.set_entry_point("guardrail")
        g.add_conditional_edges(
            "guardrail", self.route_after_guardrail, {"retrieve": "retrieve", "blocked": "blocked"}
        )
        g.add_edge("retrieve", "grade")
        g.add_conditional_edges(
            "grade", self.route_after_grade, {"rewrite": "rewrite", "generate": "generate"}
        )
        g.add_edge("rewrite", "retrieve")
        g.add_edge("generate", END)
        g.add_edge("blocked", END)
        return g.compile()

    def run(self, user_query: str) -> str:
        initial_state: Ragstate = {
            "user_query": user_query,
            "current_query": user_query,
            "retrieved_chunk": None,
            "grade": None,
            "rewrite_count": 0,
            "answer": None,
            "guard_category": None,
            "guard_message": None,
        }
        final_state = self.graph.invoke(initial_state)
        return final_state["answer"]

if __name__ == "__main__":
    agent = agents()
    bur = agent.run(user_query="how many types of modes are there in the signalling documentation")
    print(bur)