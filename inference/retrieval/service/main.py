from fastapi import FastAPI
from inference.retrieval.service.routers import retrieval

app = FastAPI()

app.include_router(retrieval.router, prefix="/retrieve", tags=["retrieval"])

@app.get("/health")
def health_check():
    return {"status": "ok"}

