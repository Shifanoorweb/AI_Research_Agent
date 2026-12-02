# AI Research Agent

An AI-powered research assistant that combines web search and document-based retrieval to help users find, understand, and organize information.

## Features

- **AI-powered responses:** Uses Google's Gemini model to understand questions and generate responses.
- **Web search:** Uses Tavily to search the internet for relevant information.
- **Document question answering:** Upload PDF and DOCX files and ask questions about their content.
- **Image understanding:** Extracts images from supported documents and uses AI vision to describe their content and read visible text.
- **Hybrid research:** Combines document search and web search to retrieve relevant information.
- **Conversation memory:** Maintains conversation history during use.
- **Source links:** Provides source URLs for web-based information.
- **Pakistan time support:** Includes current date and time using the Asia/Karachi timezone.

## Tech Stack

- Python
- Streamlit
- Google Gemini API
- Tavily Search API
- PyMuPDF
- python-docx
- Pillow
- Requests

## Project Structure

```text
AI_Research_Agent/
│
├── app.py
├── main.py
├── create_embeddings.py
├── read_documents.py
├── search_chunks.py
├── requirements.txt
├── .gitignore
└── README.md
```

## How It Works

1. The user enters a research question through the Streamlit interface.
2. The agent determines whether it needs web search, document search, or both.
3. Tavily retrieves relevant web information when web research is needed.
4. Uploaded documents are processed, divided into smaller text chunks, and converted into embeddings.
5. Gemini helps understand the question and generate a response using the retrieved information.
6. Relevant web source links are provided with the response.

## Run Locally

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd AI_Research_Agent
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**Mac/Linux:**
```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure API keys

Create a `.env` file in the project root directory:

```env
GEMINI_API_KEY=your_gemini_api_key
TAVILY_API_KEY=your_tavily_api_key
```

Replace the placeholders with your own API keys.

**Important:** Never upload your `.env` file or expose API keys in public code.

### 5. Run the application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## Deployment

The application can be deployed using Streamlit Community Cloud.

1. Connect the GitHub repository to Streamlit Community Cloud.
2. Select `app.py` as the application entry point.
3. Add the required API keys in the application's **Secrets** settings.
4. Deploy the application.

Do not store API keys in the GitHub repository.

## Requirements

The project requires valid Google Gemini and Tavily API keys. API availability, usage limits, and internet connectivity may affect the results.

Document extraction and image understanding depend on the quality and format of the uploaded files.

## Author

Developed as an AI research project.
