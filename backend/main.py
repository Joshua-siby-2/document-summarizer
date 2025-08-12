from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PyPDF2 import PdfReader
from datetime import datetime, timezone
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

def process_question(question: str, chunks: List[str]) -> tuple:
    """Helper function to process a question with chunks"""
    try:
        answer, top_chunks = answer_question_over_chunks(question, chunks)
        return answer, top_chunks
    except Exception as e:
        logger.error(f"Error processing question: {e}")
        raise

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
        "created_at": datetime.now(timezone.utc).isoformat(),
        "qa_cache": {}  # Initialize cache
    }

    logger.info(f"Stored document {file.filename} as {doc_id} with {len(chunks)} chunks")
    logger.info("PDF processing completed successfully")

    return {"summary": summary, "doc_id": doc_id, "page_count": page_count, "extracted_pages": extracted_pages}

@app.post("/qa/")
async def qa(request: QARequest):
    doc_id = request.doc_id
    question = request.question

    if doc_id not in DOC_STORE:
        raise HTTPException(status_code=404, detail="Document id not found")

    # Check cache first
    if question in DOC_STORE[doc_id]["qa_cache"]:
        return DOC_STORE[doc_id]["qa_cache"][question]

    # Process and cache if not found
    try:
        answer, top_chunks = process_question(question, DOC_STORE[doc_id]["chunks"])
        DOC_STORE[doc_id]["qa_cache"][question] = {"answer": answer, "source_chunks": top_chunks}
        return {"answer": answer, "source_chunks": top_chunks}
    except Exception as e:
        logger.error(f"QA failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/healthz")
async def healthz():
    logger.debug("Health check endpoint called")
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    logger.info("Starting FastAPI server...")
    uvicorn.run(app, host="0.0.0.0", port=8001)