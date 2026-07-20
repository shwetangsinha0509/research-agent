import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import os
import uuid
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv
from rag.ingestor import ingest_pdf
from agent.tools import set_active_collection
from agent.graph import graph
from langchain_core.messages import HumanMessage

load_dotenv()

app = FastAPI()

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)


class ChatRequest(BaseModel):
    message: str
    thread_id: str
    collection_name: str | None = None


class UploadResponse(BaseModel):
    message: str
    collection_name: str
    chunks: int
    thread_id: str


@app.post("/upload")
async def upload_pdf(
    file: UploadFile = File(...),
    thread_id: str = Form(...)
):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    collection_name = f"doc_{uuid.uuid4().hex[:8]}"

    save_path = UPLOAD_DIR / f"{collection_name}.pdf"
    with open(save_path, "wb") as f:
        f.write(await file.read())

    chunk_count = ingest_pdf(str(save_path), collection_name)
    set_active_collection(collection_name)

    return UploadResponse(
        message="Document ingested successfully.",
        collection_name=collection_name,
        chunks=chunk_count,
        thread_id=thread_id 
    )


@app.post("/chat")
async def chat(request: ChatRequest):
    try:
        if request.collection_name:
            set_active_collection(request.collection_name)

        result = graph.invoke(
            {"messages": [HumanMessage(content=request.message)]},
            config={"configurable": {"thread_id": request.thread_id}}
        )

        answer = result["messages"][-1].content
        return {"answer": answer}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
async def root():
    return FileResponse("static/index.html")