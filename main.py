from fastapi import FastAPI
from schema import GetQuery, ReturnQuery
from utils.rag import run_agent, _logger

app = FastAPI(title="FAST API RAG APPLICATION")

@app.get("/")
def read_root():
    return {"message": "Hello World! The server booted up instantly."}

@app.get("/trigger_rag", response_model=ReturnQuery)
def trigger_rag(query: str)-> ReturnQuery:

    _logger.info("----------INSIDE TRIGGER RAG")
    result = run_agent(query)

    return result