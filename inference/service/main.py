from fastapi import FastAPI
from inference.service.routers import retrieval, reranking

app = FastAPI()

app.include_router(retrieval.router, prefix="/retrieve", tags=["retrieval"])
app.include_router(reranking.router, prefix="/rerank", tags=["reranking"])

@app.get("/health")
def health_check():
    return {"status": "ok"}

