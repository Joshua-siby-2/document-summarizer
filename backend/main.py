from fastapi import FastAPI, File, UploadFile, HTTPException
from PyPDF2 import PdfReader
from typing import Optional
import sys
import os
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('app.log')
    ]
)
logger = logging.getLogger(__name__)

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from llm.huggingface_client import summarize_text

app = FastAPI()


@app.middleware("http")
async def log_requests(request, call_next):
    logger.info(f"Incoming request: {request.method} {request.url}")
    try:
        response = await call_next(request)
        logger.info(f"Response status: {response.status_code}")
        return response
    except Exception as e:
        logger.error(f"Request failed: {str(e)}")
        raise


@app.post("/summarize/")
async def summarize_pdf(file: UploadFile = File(...)):
    """
    Accepts a PDF file, extracts the text, and returns a summary.
    """
    logger.info(f"Starting PDF processing for file: {file.filename}")

    # Validate file type
    # if file.content_type != "application/pdf":
    #     error_msg = f"Invalid file type: {file.content_type}"
    #     logger.error(error_msg)
    #     raise HTTPException(status_code=400, detail=error_msg)

    try:
        # Process PDF
        logger.info("Attempting to read PDF file")
        start_time = datetime.now()

        pdf_reader = PdfReader(file.file)
        text = ""
        page_count = 0
        extracted_pages = 0

        for page in pdf_reader.pages:
            page_count += 1
            page_text = page.extract_text()
            if page_text:
                extracted_pages += 1
                text += page_text

        logger.info(f"Processed {page_count} pages, extracted text from {extracted_pages} pages")
        logger.info(f"Text extraction completed in {(datetime.now() - start_time).total_seconds():.2f} seconds")

        # Validate extracted text
        if not text.strip():
            error_msg = "No text could be extracted from the PDF"
            logger.error(error_msg)
            raise HTTPException(status_code=400, detail=error_msg)

        logger.info(f"Extracted text length: {len(text)} characters")
        logger.debug(f"First 200 chars: {text[:200]}...")  # Only in debug mode

        # Generate summary
        logger.info("Starting summarization process")
        summary_start = datetime.now()

        try:
            summary = summarize_text(text)
            logger.info(f"Summarization completed in {(datetime.now() - summary_start).total_seconds():.2f} seconds")
            logger.info(f"Summary length: {len(summary)} characters")
            logger.debug(f"Summary content: {summary}")  # Only in debug mode

            return {"summary": summary}

        except Exception as e:
            error_msg = f"Summarization failed: {str(e)}"
            logger.error(error_msg)
            raise HTTPException(status_code=500, detail=error_msg)

    except HTTPException:
        raise  # Re-raise HTTP exceptions as they're already logged

    except Exception as e:
        error_msg = f"Unexpected error processing PDF: {str(e)}"
        logger.error(error_msg, exc_info=True)
        raise HTTPException(status_code=500, detail=error_msg)


if __name__ == "__main__":
    import uvicorn
    logger.info("Starting FastAPI server")
    uvicorn.run(app, host="0.0.0.0", port=8001, log_level="info")