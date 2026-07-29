from fastapi import FastAPI
from Rag_Architecture.agents.agent_architecture import agents
from Rag_Architecture.api.schemas import QueryRequest

app = FastAPI()
agent = agents()

@app.get("/")
def welcome_screen():
    return {"status":"welcome to Rag system architecture use : /health for health and /query for query"}

@app.get("/health")
def health():
    return {"status":"ok"}

@app.post("/query")
def query(requests: QueryRequest):
    answer = agent.run(requests.user_query)
    return {"answer":answer}
