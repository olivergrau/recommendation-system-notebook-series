from fastapi import FastAPI
from inference.recommend.service import router
import requests

app = FastAPI()
app.include_router(router.router, prefix="/recommend", tags=["recommendation"])

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.get("/test-connection")
def test_connection():
    try:
        retrieval = requests.get("http://retrieval:8000/health", timeout=3)
        reranking = requests.get("http://reranking:8000/health", timeout=3)

        return {
            "retrieval": {
                "ok": retrieval.ok,
                "status": retrieval.status_code,
                "response": retrieval.text
            },
            "reranking": {
                "ok": reranking.ok,
                "status": reranking.status_code,
                "response": reranking.text
            }
        }

    except Exception as e:
        return {"error": str(e)}