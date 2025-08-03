import streamlit as st
import requests
from io import BytesIO
import time

# Set page config
st.set_page_config(
    page_title="Document Summarization Tool",
    page_icon="📄",
    layout="centered"
)

# Custom CSS for better styling
st.markdown("""
    <style>
        .stProgress > div > div > div > div {
            background-color: #1d70b8;
        }
        .stSpinner > div {
            margin: 0 auto;
        }
        .summary-box {
            padding: 1rem;
            border-radius: 0.5rem;
            background-color: #f0f2f6;
            margin-top: 1rem;
        }
    </style>
""", unsafe_allow_html=True)


def main():
    st.title("📄 Document Summarization Tool")
    st.markdown("Upload a PDF document to generate an AI-powered summary")

    # File uploader with custom styling
    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type="pdf",
        accept_multiple_files=False,
        help="Maximum file size: 200MB"
    )

    if uploaded_file is not None:
        try:
            # Create a progress bar and status area
            progress_bar = st.progress(0)
            status_text = st.empty()

            # Display file info
            with st.expander("📂 Uploaded File Details", expanded=False):
                col1, col2 = st.columns(2)
                col1.metric("File Name", uploaded_file.name)
                col2.metric("File Size", f"{len(uploaded_file.getvalue()) / 1024:.2f} KB")

            # Step 1: Preparing document
            status_text.info("🔍 Preparing document for processing...")
            progress_bar.progress(10)
            time.sleep(0.5)  # Simulate processing

            # Step 2: Uploading to server
            status_text.info("📤 Uploading document to server...")
            progress_bar.progress(30)

            # Create proper file upload with headers
            files = {
                'file': (uploaded_file.name, uploaded_file.getvalue(), 'application/pdf')
            }

            # Step 3: Processing with spinner
            status_text.info("🧠 Generating summary with AI...")
            progress_bar.progress(60)

            with st.spinner("This may take a moment depending on document size..."):
                response = requests.post(
                    "http://127.0.0.1:8001/summarize/",
                    files=files,
                    timeout=60  # 60 seconds timeout
                )

            # Step 4: Display results
            progress_bar.progress(100)
            time.sleep(0.5)  # Small delay for smooth progress completion

            if response.status_code == 200:
                summary = response.json()['summary']
                status_text.success("✅ Summary generated successfully!")
                progress_bar.empty()

                # Display summary in a nice box
                st.subheader("📝 Summary")
                with st.container():
                    st.markdown(f'<div class="summary-box">{summary}</div>', unsafe_allow_html=True)

                # Add download button
                st.download_button(
                    label="📥 Download Summary",
                    data=summary,
                    file_name=f"{uploaded_file.name.split('.')[0]}_summary.txt",
                    mime="text/plain"
                )
            else:
                progress_bar.empty()
                error_detail = response.json().get('detail', 'Unknown error occurred')
                status_text.error(f"❌ Failed to summarize document: {error_detail}")
                st.error(f"Server response: {response.status_code} - {error_detail}")

        except requests.exceptions.RequestException as e:
            progress_bar.empty()
            status_text.error("❌ Connection error - Could not reach the summarization service")
            st.error(f"Error details: {str(e)}")
        except Exception as e:
            progress_bar.empty()
            status_text.error("❌ An unexpected error occurred")
            st.error(f"Error details: {str(e)}")
        finally:
            # Small delay before clearing status to let user see final message
            time.sleep(2)
            status_text.empty()


if __name__ == "__main__":
    main()