from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager
from Rag_Architecture.agents.agent_architecture import agents
from Rag_Architecture.api.schemas import Queryrequest, Queryrewrite
state = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("loading agent pipeline... ")
    state["agent"]=agents()
    print("agent ready!")
    yield
    state.clear()

app = FastAPI(title="Openrails documentation rag api", lifespan=lifespan)

@app.get("/health")
def health():
    return{"state":"ok"}

@app.post("/query",response_model=Queryrewrite)
def query(request: Queryrequest):
    agent = state.get("agent")
    if agent is None:
        raise HTTPException(status_code=503, detail="Agent not ready")

    if not request.query.strip():
        raise HTTPException(status_code=400,detail="query cannot be empty")

    try:
        initial_state = {
            "user_query": request.query,
            "current_query": request.query,
            "retrieved_chunk": None,
            "grade": None,
            "rewrite_count": 0,
            "answer": None,
            "guard_category": None,
            "guard_message": None,
        }
        final_state = agent.graph.invoke(initial_state)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pipeline error: {str(e)}")

    return Queryrewrite(
        answer=final_state.get("answer", ""),
        guard_category=final_state.get("guard_category"),
        grade=final_state.get("grade"),
        rewrite_count=final_state.get("rewrite_count", 0),
        retrieved_chunk=final_state.get("retrieved_chunk"),
    )