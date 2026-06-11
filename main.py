from fastapi import FastAPI
from schema import GetQuery, ReturnQuery
from utils.rag import run_agent, _logger

app = FastAPI(title="FAST API RAG APPLICATION")

_logger.info("---------MAIN FILE IS GETTING LOADED----------")

@app.get("/")
def read_root():
    return {"message": "Hello World! The server booted up instantly."}

@app.post("/trigger_rag", response_model=ReturnQuery)
def trigger_rag(payload: GetQuery) -> ReturnQuery:
    _logger.info("----------INSIDE TRIGGER RAG")

    result = run_agent(payload.query)

    return ReturnQuery(response=result)
