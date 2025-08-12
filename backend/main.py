from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PyPDF2 import PdfReader
from datetime import datetime, timezone  # Updated datetime import
import os
import uuid
import logging
from typing import List, Dict

# local llm helpers
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from llm.huggingface_client import summarize_text, answer_question_over_chunks, chunk_text

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# In-memory store: maps doc_id -> {"text": ..., "chunks": [...], "meta": ...}
DOC_STORE: Dict[str, Dict] = {}


class QARequest(BaseModel):
    doc_id: str
    question: str


@app.post("/summarize/")
async def summarize_pdf(file: UploadFile = File(...)):
    logger.info(f"Starting PDF processing for file: {file.filename}")
    try:
        logger.info("Attempting to read PDF file...")
        pdf_reader = PdfReader(file.file)
        logger.info("PDF file read successfully")
    except Exception as e:
        logger.error(f"Failed to read PDF: {e}")
        raise HTTPException(status_code=400, detail=f"Invalid PDF: {e}")

    logger.info("Extracting text from PDF pages...")
    text = []
    page_count = 0
    extracted_pages = 0
    for page in pdf_reader.pages:
        page_count += 1
        page_text = page.extract_text()
        if page_text:
            extracted_pages += 1
            text.append(page_text)
        logger.debug(f"Processed page {page_count} - extracted: {bool(page_text)}")

    full_text = "\n\n".join(text).strip()
    if not full_text:
        logger.error("No text could be extracted from PDF")
        raise HTTPException(status_code=400, detail="No text could be extracted from PDF")

    logger.info(f"Extracted text from {extracted_pages}/{page_count} pages")

    # Summarize
    try:
        logger.info("Starting summarization process...")
        summary = summarize_text(full_text)
        logger.info("Summarization completed successfully")
    except Exception as e:
        logger.error(f"Summarization failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    # Create chunks and store for QA
    logger.info("Creating text chunks for QA...")
    chunks = chunk_text(full_text)

    # Generate doc_id here before using it
    doc_id = str(uuid.uuid4())

    # store - using timezone-aware datetime
    DOC_STORE[doc_id] = {
        "filename": file.filename,
        "text": full_text,
        "chunks": chunks,
        "created_at": datetime.now(timezone.utc).isoformat()  # Fixed datetime usage
    }

    logger.info(f"Stored document {file.filename} as {doc_id} with {len(chunks)} chunks")
    logger.info("PDF processing completed successfully")

    return {"summary": summary, "doc_id": doc_id, "page_count": page_count, "extracted_pages": extracted_pages}


@app.post("/qa/")
async def qa(request: QARequest):
    logger.info(f"Starting QA processing for document {request.doc_id}")
    payload = request.model_dump()  # Changed from .dict() to .model_dump()
    doc_id = payload.get("doc_id")
    question = payload.get("question")

    if doc_id not in DOC_STORE:
        logger.error(f"Document ID not found: {doc_id}")
        raise HTTPException(status_code=404, detail="Document id not found")

    doc = DOC_STORE[doc_id]
    chunks = doc["chunks"]

    try:
        logger.info("Retrieving relevant chunks and generating answer...")
        answer, top_chunks = answer_question_over_chunks(question, chunks)  # Removed top_k parameter
        logger.info("QA processing completed successfully")
        return {"answer": answer, "source_chunks": top_chunks}
    except Exception as e:
        logger.error(f"QA failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# Simple health
@app.get("/healthz")
async def healthz():
    logger.debug("Health check endpoint called")
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn

    logger.info("Starting FastAPI server...")
    uvicorn.run(app, host="0.0.0.0", port=8001)