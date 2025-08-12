import streamlit as st
import requests
import time
from io import BytesIO

st.set_page_config(page_title="Document Summarization + Chat", page_icon="📄", layout="centered")

st.markdown("""
    <style>
        .summary-box { padding: 1rem; border-radius: 0.5rem; background-color: #f0f2f6; margin-top: 1rem; }
        .chat-box { padding: 0.75rem; border-radius: 0.5rem; background-color: #ffffff; border: 1px solid #e6e6e6; margin-bottom: 0.5rem }
        .user { font-weight: 600; }
        .bot { color: #0b5fff; font-weight: 600; }
    </style>
""", unsafe_allow_html=True)

BACKEND_URL = "http://127.0.0.1:8001"

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

st.title("📄 Document Summarization + Chat")
st.markdown("Upload a PDF to get a summary and then ask follow-up questions about its content.")

uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")

if uploaded_file is not None:
    # PDF Upload and Processing Section
    with st.spinner("Uploading and processing PDF..."):
        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
        try:
            resp = requests.post(f"{BACKEND_URL}/summarize/", files=files, timeout=120)
        except Exception as e:
            st.error(f"Could not reach backend: {e}")
            st.stop()

    if resp.status_code != 200:
        st.error(f"Error processing PDF: {resp.status_code} - {resp.text}")
        st.stop()

    data = resp.json()
    summary = data.get("summary", "")
    doc_id = data.get("doc_id")

    st.subheader("📝 Summary")
    st.markdown(f"<div class=\"summary-box\">{summary}</div>", unsafe_allow_html=True)

    st.download_button(label="📥 Download Summary", data=summary,
                       file_name=f"{uploaded_file.name.split('.')[0]}_summary.txt")

    st.subheader("💬 Ask questions about the document")

    # Question Answering Section
    question = st.text_input("Ask a question about the uploaded document:")
    if st.button("Ask") and question.strip():
        with st.spinner("Generating answer..."):
            try:
                payload = {"doc_id": doc_id, "question": question}
                qa_resp = requests.post(f"{BACKEND_URL}/qa/", json=payload, timeout=60)
            except Exception as e:
                st.error(f"Error contacting backend: {e}")
                st.stop()

        if qa_resp.status_code == 200:
            answer_obj = qa_resp.json()
            answer = answer_obj.get("answer")

            # Update chat history
            st.session_state.chat_history.append({"role": "user", "text": question})
            st.session_state.chat_history.append({"role": "bot", "text": answer})
        else:
            st.error(f"Error getting answer: {qa_resp.status_code} - {qa_resp.text}")

    # Display chat history
    if st.session_state.chat_history:
        st.subheader("Conversation")
        for msg in st.session_state.chat_history[::-1]:  # newest first
            role = msg["role"]
            text = msg["text"]
            if role == "user":
                st.markdown(f"<div class=\"chat-box\"><span class=\"user\">You:</span> {text}</div>",
                            unsafe_allow_html=True)
            else:
                st.markdown(f"<div class=\"chat-box\"><span class=\"bot\">Assistant:</span> {text}</div>",
                            unsafe_allow_html=True)

    st.info("Tip: ask specific questions (e.g., 'What are the main findings?' or 'List the recommendations on page 4')")