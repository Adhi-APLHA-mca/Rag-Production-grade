from dotenv import load_dotenv
from fastapi import FastAPI
from Rag_Architecture.agents.agent_architecture import agents
from Rag_Architecture.api.schemas import QueryRequest
import uuid

load_dotenv()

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
    session_id = requests.session_id or str(uuid.uuid4())
    answer = agent.run(requests.user_query,session_id=session_id)
    return {"answer": answer, "session_id": session_id}
