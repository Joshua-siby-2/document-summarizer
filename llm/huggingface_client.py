from transformers import pipeline, logging
import os

# Enable verbose logging
logging.set_verbosity_info()


def summarize_text(text):
    """Enhanced with download progress"""
    os.environ['HF_HUB_VERBOSITY'] = 'info'  # Show download progress

    try:
        summarizer = pipeline(
            "summarization",
            model="sshleifer/distilbart-cnn-12-6",  # 1.6GB → 500MB
            device=-1
        )
        return summarizer(text, max_length=150, min_length=30)[0]['summary_text']
    except Exception as e:
        print(f"Summarization error: {str(e)}")
        raise