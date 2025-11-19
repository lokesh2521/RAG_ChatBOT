from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from rag_chain import RAGService


app = FastAPI(title="RAG Project")
rag = RAGService()



# Serve static files (CSS, frontend folder)
app.mount("/static", StaticFiles(directory="frontend"), name="static")

# root URL to open index.html

@app.get("/")
def read_root():
    return FileResponse("frontend/index.html")


class Query(BaseModel):
    question: str


@app.post("/ask")
def ask(request: Query):
    answer = rag.answer(request.question)
    return {"answer": answer}
