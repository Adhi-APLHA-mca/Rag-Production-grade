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
from langgraph.checkpoint.redis import RedisSaver

class RewriteQuery(BaseModel):
    llm_query: str

class agentdecision(BaseModel):
    llm_query: str = Field(description="Query to send to the LLM.")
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
    chat_history: list[dict[str, str]]

MAX_REWRITES = 2

class agents:
    def __init__(self):
        self.model = ChatGroq(model="llama-3.3-70b-versatile")
        self.retrival = retrival()
        self.guardrails = Guardrails()
        self.evaluator = self.model.with_structured_output(agentdecision)
        self.rewritequery = self.model.with_structured_output(RewriteQuery)
        self.checkpointer_cm = RedisSaver.from_conn_string("redis://localhost:6379")
        self.checkpointer = self.checkpointer_cm.__enter__()
        self.checkpointer.setup()
        self.graph = self._build_graph()

    def guardrail_node(self, state: Ragstate) -> Ragstate:
        decision = self.guardrails.check(state["user_query"])
        print(f"[guardrail] category={decision.category}")
        if decision.category in ("valid", "meta"):
            return {"guard_category": decision.category}
        return {"guard_category": decision.category, "guard_message": decision.reply, "answer": decision.reply}

    def route_after_guardrail(self, state: Ragstate) -> str:
        if state["guard_category"] == "valid":
            return "retrieve"
        if state["guard_category"] == "meta":
            return "meta"
        return "blocked"

    def blocked_node(self, state: Ragstate) -> Ragstate:
        print(f"[SYSTEM] Guardrail triggered: {state['guard_category']} — {state['guard_message']}")
        return {"answer": state["guard_message"]}

    def meta_node(self, state: Ragstate) -> Ragstate:
        history_text = "\n".join(
            f"{m['role']}: {m['content']}" for m in state.get("chat_history", [])
        )
        if not history_text:
            return {"answer": "We haven't discussed anything yet — this is the start of our conversation."}
        response = self.model.invoke(
            f"Conversation so far:\n{history_text}\n\n"
            f"Answer this question about the conversation itself, using only what's shown above: "
            f"{state['user_query']}"
        )
        return {"answer": response.content}

    def retrive_node(self, state: Ragstate) -> Ragstate:
        result = self.retrival.retrival_search(query=state["current_query"])
        chunk_text = result[0].metadata["text"] if result else ""
        return {"retrieved_chunk": chunk_text}

    def grade_node(self, state: Ragstate) -> Ragstate:
        if not state["retrieved_chunk"]:
            return {"grade": "rewrite"}
        msg = self.evaluator.invoke(
            f"Chunk retrieved: {state['retrieved_chunk']}. "
            f"Does it answer the following user question: {state['user_query']}? "
            f"Set grade='generate' if yes, grade='rewrite' if no."
        )
        return {"grade": msg.grade}

    def rewrite_node(self, state: Ragstate) -> Ragstate:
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
            "current_query": result.llm_query,
            "rewrite_count": state["rewrite_count"] + 1,
        }

    def update_history_nodes(self, state: Ragstate) -> Ragstate:
        history = state.get("chat_history", [])
        history = history + [
            {"role": "user", "content": state["user_query"]},
            {"role": "assistant", "content": state["answer"]},
        ]
        return {"chat_history": history}

    def generate_node(self, state: Ragstate) -> Ragstate:
        history_text = "\n".join(
            f"{m['role']}: {m['content']}" for m in state.get("chat_history", [])[-6:]
        )
        response = self.model.invoke(
            f"Conversation so far:\n{history_text}\n\n"
            f"Context:\n{state['retrieved_chunk']}\n\n"
            f"Answer this question using only the context above: {state['user_query']}"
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
        g.add_node("meta", self.meta_node)
        g.add_node("retrieve", self.retrive_node)
        g.add_node("grade", self.grade_node)
        g.add_node("rewrite", self.rewrite_node)
        g.add_node("generate", self.generate_node)
        g.add_node("update_history", self.update_history_nodes)

        g.set_entry_point("guardrail")
        g.add_conditional_edges(
            "guardrail",
            self.route_after_guardrail,
            {"retrieve": "retrieve", "meta": "meta", "blocked": "blocked"},
        )
        g.add_edge("retrieve", "grade")
        g.add_conditional_edges(
            "grade", self.route_after_grade, {"rewrite": "rewrite", "generate": "generate"}
        )
        g.add_edge("rewrite", "retrieve")
        g.add_edge("generate", "update_history")
        g.add_edge("meta", "update_history")
        g.add_edge("blocked", "update_history")
        g.add_edge("update_history", END)
        return g.compile(checkpointer=self.checkpointer)

    def run(self, user_query: str, session_id: str) -> str:
        initial_state = {
            "user_query": user_query,
            "current_query": user_query,
            "retrieved_chunk": None,
            "grade": None,
            "rewrite_count": 0,
            "answer": None,
            "guard_category": None,
            "guard_message": None,
        }
        config = {"configurable": {"thread_id": session_id}}
        final_state = self.graph.invoke(initial_state, config=config)
        return final_state["answer"]


if __name__ == "__main__":
    agent = agents()
    sid = "test-session-1"
    print(agent.run(user_query="speedposts and speed limit set by signals", session_id=sid))
    print(agent.run(user_query="what was my 1st question?", session_id=sid))