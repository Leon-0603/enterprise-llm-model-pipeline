# app/main.py

from fastapi import FastAPI
from pydantic import BaseModel
from app.router import route_query

app = FastAPI(title="QA System Demo API", version="1.0")

class QueryRequest(BaseModel):
    question: str
    mode: str = "auto"  # auto / rag / sft

@app.get("/")
def root():
    return {"status": "ok", "message": "QA API is running"}

@app.post("/query")
def query_endpoint(payload: QueryRequest):

    return route_query(payload.question, payload.mode)
