
import os
import sys
import subprocess
import streamlit as st
import main as agent


# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="AI Research Agent",
    page_icon="🤖",
    layout="wide"
)


# =====================================
# PROJECT FOLDER
# =====================================

BASE_FOLDER = os.path.dirname(os.path.abspath(__file__))

DOCUMENTS_FOLDER = os.path.join(
    BASE_FOLDER, "documents"
)

os.makedirs(DOCUMENTS_FOLDER, exist_ok=True)


# =====================================
# SESSION STATE
# =====================================

if "chat" not in st.session_state:

    previous_history = agent.load_memory()

    st.session_state.chat = agent.create_chat(
        previous_history
    )


if "messages" not in st.session_state:

    st.session_state.messages = []

    for item in agent.load_memory():

        text_parts = []

        for part in item.parts or []:

            if getattr(part, "text", None):
                text_parts.append(part.text)

        if text_parts:

            role = (
                "assistant"
                if item.role == "model"
                else "user"
            )

            st.session_state.messages.append({
                "role": role,
                "content": "\n".join(text_parts)
            })


# =====================================
# SIDEBAR
# =====================================

with st.sidebar:

    st.title("🤖 AI Research Agent")

    st.caption("Your personal AI research assistant")

    st.divider()

    # ---------------------------------
    # DOCUMENT UPLOAD
    # ---------------------------------

    st.subheader("📚 Document Library")

    uploaded_files = st.file_uploader(
        "Upload PDF or DOCX files",
        type=["pdf", "docx"],
        accept_multiple_files=True
    )

    if st.button(
        "📥 Process Documents",
        use_container_width=True
    ):

        if not uploaded_files:

            st.warning("Please select at least one file.")

        else:

            saved_files = []

            # Save uploaded files
            for uploaded_file in uploaded_files:

                file_path = os.path.join(
                    DOCUMENTS_FOLDER,
                    os.path.basename(uploaded_file.name)
                )

                with open(file_path, "wb") as file:

                    file.write(uploaded_file.getbuffer())

                saved_files.append(uploaded_file.name)

            st.info(
                f"Saved {len(saved_files)} file(s). "
                "Starting document processing..."
            )

            try:

                # Step 1: Extract document text and images
                with st.spinner(
                    "Extracting text and images..."
                ):

                    read_result = subprocess.run(
                        [
                            sys.executable,
                            "read_documents.py"
                        ],
                        cwd=BASE_FOLDER,
                        capture_output=True,
                        text=True,
                        check=True
                    )

                # Step 2: Generate descriptions and embeddings
                with st.spinner(
                    "Generating image descriptions, OCR and embeddings..."
                ):

                    embedding_result = subprocess.run(
                        [
                            sys.executable,
                            "create_embeddings.py"
                        ],
                        cwd=BASE_FOLDER,
                        capture_output=True,
                        text=True,
                        check=True
                    )

                # Step 3: Load updated embeddings into agent
                agent.document_chunks = (
                    agent.load_document_embeddings()
                )

                st.success(
                    "Documents processed successfully!"
                )

                st.write(
                    "Updated document chunks:",
                    len(agent.document_chunks)
                )

                st.write("Uploaded files:")

                for filename in saved_files:
                    st.write(f"✅ {filename}")

                with st.expander("Processing details"):

                    st.write("Document extraction output:")

                    st.code(
                        read_result.stdout or "No output"
                    )

                    st.write("Embedding generation output:")

                    st.code(
                        embedding_result.stdout or "No output"
                    )

            except subprocess.CalledProcessError as error:

                st.error(
                    "Document processing failed. "
                    "Please check the error details below."
                )

                st.code(
                    error.stderr or error.stdout or str(error)
                )

            except Exception as error:

                st.error(
                    f"Something went wrong: {error}"
                )

    st.divider()

    # ---------------------------------
    # SYSTEM STATUS
    # ---------------------------------

    st.subheader("System Status")

    st.success("Gemini Connected")

    st.success("Tavily Connected")

    st.success("RAG Connected")

    st.write(
        "📚 Document chunks:",
        len(agent.document_chunks)
    )

    st.divider()

    # ---------------------------------
    # SEARCH CAPABILITIES
    # ---------------------------------

    st.subheader("Search Capabilities")

    st.write("🔎 Internet Search")

    st.write("📄 Local Document Search")

    st.write("🔗 Hybrid Search")

    st.write("🖼️ Image Description + OCR")

    st.divider()

    st.caption(
        "The AI automatically selects the appropriate "
        "search tool based on your question."
    )


# =====================================
# MAIN CHAT INTERFACE
# =====================================

st.title("🤖 AI Research Agent")

st.write(
    "Ask questions, research topics, or search your "
    "university documents."
)

st.divider()


# =====================================
# DISPLAY CHAT HISTORY
# =====================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# =====================================
# USER INPUT
# =====================================

question = st.chat_input(
    "Ask your AI Research Agent..."
)


if question:

    # Display user question
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.markdown(question)


    # Generate AI response
    with st.chat_message("assistant"):

        with st.spinner("Researching your question..."):

            try:

                agent.last_extracted_sources.clear()

                response = agent.retry_gemini_request(
                    lambda: st.session_state.chat.send_message(
                        question
                    )
                )

                answer = response.text or (
                    "The AI did not return a text response."
                )

                st.markdown(answer)

                # -----------------------------
                # CITATION VALIDATION
                # -----------------------------

                verified, unverified = (
                    agent.validate_citations(answer)
                )

                if verified:

                    with st.expander("Verified Sources"):

                        for url in verified:

                            st.markdown(
                                f"- [{url}]({url})"
                            )

                if unverified:

                    with st.expander("Unverified URLs"):

                        for url in unverified:

                            st.warning(url)

                # -----------------------------
                # SAVE CONVERSATION
                # -----------------------------

                agent.save_memory(
                    st.session_state.chat.get_history()
                )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as error:

                st.error(
                    f"Something went wrong: {error}"
                )
