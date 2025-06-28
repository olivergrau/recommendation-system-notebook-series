from fastapi import FastAPI
from inference.reranking.service.routers import reranking

app = FastAPI()

app.include_router(reranking.router, prefix="/rerank", tags=["reranking"])

@app.get("/health")
def health_check():
    return {"status": "ok"}

