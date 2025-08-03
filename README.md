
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
