Project Overview

Built a document summarization tool using:

    Backend: FastAPI (Python) + Hugging Face Transformers

    Frontend: Streamlit (UI)

    Core Functionality: Upload PDF → Extract text → Generate summary using AI

Topics Learned
1. Backend Development with FastAPI

    Handling file uploads (UploadFile)

    PDF text extraction using PyPDF2

    Creating API endpoints for summarization

    Error handling and logging

2. Hugging Face Transformers

    Using pipeline("summarization") for text summarization

    Model selection (facebook/bart-large-cnn, sshleifer/distilbart-cnn-12-6)

    Handling model downloads and caching

    Optimizing summarization parameters (max_length, min_length)

3. Streamlit Frontend

    File uploader widget (st.file_uploader)

    Displaying loading indicators (st.spinner, st.progress)

    Error handling and user feedback (st.error, st.success)

    Improving UI with custom CSS and layout

4. Deployment & Debugging

    Running FastAPI with uvicorn

    Logging for debugging (logging module)

    Handling large file uploads (200MB limit)

    Windows-specific issues (symlinks, file caching)

Issues Faced & Solutions Applied

Hugging Face Transformers

    Simplifies NLP tasks but requires proper model selection.

    First-time model downloads can be slow (~5-15 mins).

    Explicitly specifying a model (facebook/bart-large-cnn) avoids warnings.

Error Handling is Critical

    Added logs for identifying error

User Experience (UX) Improvements

    Loading indicators (st.spinner, st.progress) prevent UI freezing.

    Clear error messages help users understand issues.

Windows-Specific Challenges

    Hugging Face cache uses symlinks (requires Developer Mode or admin rights).

    Workarounds: Ignore warnings or enable Windows Developer Mode.

Performance Optimizations

    Use hf_xet for faster model downloads.

    Smaller models (distilbart-cnn-12-6) reduce load time.


# Document Summarization Tool

This tool summarizes PDF documents using a Hugging Face transformer model.

## How to Run

1.  **Install dependencies:**
    ```bash
    pip install -r backend/requirements.txt
    pip install -r frontend/requirements.txt
    pip install -r llm/requirements.txt
    ```

2.  **Run the backend server:**
    ```bash
    uvicorn backend.main:app --reload
    ```

3.  **Run the frontend application:**
    ```bash
    streamlit run frontend/app.py
    ```

4.  Open your browser and navigate to the URL provided by Streamlit.
