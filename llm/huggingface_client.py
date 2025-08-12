import logging
from transformers import pipeline
from typing import List  # Add this import

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Initialize pipelines as None
summarizer = None
qa_pipeline = None

def get_summarizer():
    global summarizer
    if summarizer is None:
        logger.info("Loading Hugging Face summarization pipeline...")
        summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
        logger.info("Summarizer model loaded successfully.")
    return summarizer

def get_qa_pipeline():
    global qa_pipeline
    if qa_pipeline is None:
        logger.info("Loading Hugging Face question-answering pipeline...")
        qa_pipeline = pipeline("question-answering", model="distilbert-base-cased-distilled-squad")
        logger.info("Question-answering model loaded successfully.")
    return qa_pipeline

def summarize_text(text: str, max_length: int = 150, min_length: int = 50) -> str:
    """Summarize the given text using a pre-trained model."""
    logger.info(f"Summarizing text of length {len(text)} characters.")
    try:
        summarizer = get_summarizer()
        summary = summarizer(text, max_length=max_length, min_length=min_length, do_sample=False)
        result = summary[0]['summary_text']
        logger.info(f"Summary generated successfully. Length: {len(result)} characters.")
        return result
    except Exception as e:
        logger.error(f"Error during summarization: {e}", exc_info=True)
        raise


def answer_question_over_chunks(question: str, chunks: List[str]) -> tuple:
    """Improved version that combines information from multiple chunks"""
    try:
        qa = get_qa_pipeline()
        answers = []

        # Process all chunks and collect answers
        for chunk in chunks:
            try:
                result = qa(question=question, context=chunk)
                answers.append({
                    'answer': result['answer'],
                    'score': result['score'],
                    'context': chunk
                })
            except Exception as e:
                continue

        if not answers:
            return "I couldn't find an answer in the document.", []

        # Combine high-scoring answers
        answers.sort(key=lambda x: x['score'], reverse=True)
        combined_answer = "\n".join([ans['answer'] for ans in answers[:3]])
        top_chunks = [ans['context'] for ans in answers[:3]]

        return combined_answer, top_chunks
    except Exception as e:
        logger.error(f"QA error: {e}")
        raise

def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 200) -> List[str]:
    """Split text into overlapping chunks by characters."""
    text = text.replace('\r', '')
    chunks = []
    start = 0
    length = len(text)
    while start < length:
        end = start + chunk_size
        chunk = text[start:end]
        # Expand to nearest newline or space at end to avoid cutting words abruptly
        if end < length and '\n' in text[end:end+50]:
            extra_end = text.find('\n', end, min(length, end+50))
            if extra_end != -1:
                end = extra_end
                chunk = text[start:end]
        chunks.append(chunk.strip())
        start = end - overlap
        if start < 0:
            start = 0
    return [c for c in chunks if c]

__all__ = ["summarize_text", "answer_question_over_chunks", "chunk_text"]