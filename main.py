
import os
import json
import requests
import math
import re
import time

from datetime import datetime
from zoneinfo import ZoneInfo

from google import genai
from google.genai import types
from dotenv import load_dotenv


# =====================================
# LOAD API KEYS
# =====================================

load_dotenv()

gemini_key = os.getenv("GEMINI_API_KEY")
tavily_key = os.getenv("TAVILY_API_KEY")

# =====================================
# CURRENT DATE AND TIME
# =====================================

def get_current_datetime():
    """Get current date and time in Pakistan."""

    current_time = datetime.now(
        ZoneInfo("Asia/Karachi")
    )

    return current_time.strftime(
        "Today is %A, %B %d, %Y.\n"
        "Current time is %I:%M %p.\n"
        "Timezone: Pakistan Standard Time (PKT)."
    )

MEMORY_FILE = "memory.json"
EMBEDDINGS_FILE = "embeddings.json"

last_web_urls = []
last_extracted_sources = []


# =====================================
# LOAD PREVIOUS CONVERSATION
# =====================================

def load_memory():

    if os.path.exists(MEMORY_FILE):

        with open(MEMORY_FILE, "r", encoding="utf-8") as file:

            content = file.read().strip()

            if not content:
                return []

            saved_history = json.loads(content)

        history = []

        for item in saved_history:

            history.append(
                types.Content(
                    role=item["role"],
                    parts=[types.Part(text=item["text"])]
                )
            )

        return history

    return []


# =====================================
# SAVE CONVERSATION
# =====================================

def save_memory(history):

    saved_history = []

    for item in history:

        text_parts = []

        for part in item.parts or []:

            if getattr(part, "text", None):
                text_parts.append(part.text)

        if text_parts and item.role in ("user", "model"):

            saved_history.append({
                "role": item.role,
                "text": "\n".join(text_parts)
            })

    with open(MEMORY_FILE, "w", encoding="utf-8") as file:

        json.dump(
            saved_history,
            file,
            indent=4,
            ensure_ascii=False
        )


# =====================================
# LOAD DOCUMENT EMBEDDINGS
# =====================================

def load_document_embeddings():

    if not os.path.exists(EMBEDDINGS_FILE):
        print("Warning: embeddings.json not found.")
        return []

    with open(EMBEDDINGS_FILE, "r", encoding="utf-8") as file:

        return json.load(file)


# =====================================
# TAVILY INTERNET SEARCH
# =====================================





def search_web(query: str) -> str:
    """Search the internet for recent or external information."""

    print("\n[DEBUG] search_web() function was called!")
    print("[Agent decided to search the internet...]")

    url = "https://api.tavily.com/search"

    data = {
        "api_key": tavily_key,
        "query": query,
        "search_depth": "basic",
        "max_results": 5
    }

    try:
        response = requests.post(
            url,
            json=data,
            timeout=30
        )

        print("[DEBUG] Tavily status:", response.status_code)
        response.raise_for_status()

        results = response.json().get("results", [])

        print("[DEBUG] Tavily results count:", len(results))

        # Clear previous search URLs
        global last_web_urls
        last_web_urls.clear()

        if results:
            print("[DEBUG] First result:", results[0])

        for result in results:
            web_url = result.get("url")

            if web_url and web_url not in last_web_urls:
                last_web_urls.append(web_url)
                print("[Saved URL]:", web_url)

        if not results:
            return "No search results were found."

        formatted_results = []

        for index, result in enumerate(results, start=1):
            formatted_results.append(
                f"""
Source {index}
Title: {result.get("title", "")}
URL: {result.get("url", "")}
Relevance Score: {result.get("score", "Not available")}
Publication Date: {result.get("published_date", "Not available")}
Information: {result.get("content", "")}
"""
            )

        return "\n".join(formatted_results)

    except requests.exceptions.RequestException as error:
        print("\n[TAVILY NETWORK ERROR]:", repr(error))
        return f"Tavily search failed: {error}"




def extract_web_content(urls: list[str]) -> str:
    """Extract webpage content and store it for claim verification."""

    global last_extracted_sources

    print("\n[DEBUG] extract_web_content() was called!")

    # Start fresh for the new extraction
    last_extracted_sources.clear()

    url = "https://api.tavily.com/extract"

    data = {
        "api_key": tavily_key,
        "urls": urls,
        "extract_depth": "basic"
    }

    try:
        response = requests.post(
            url,
            json=data,
            timeout=30
        )

        print("[DEBUG] Tavily Extract status:", response.status_code)

        response.raise_for_status()

        results = response.json().get("results", [])

        extracted_content = []

        for result in results:

            source_url = result.get("url", "")
            page_content = result.get("raw_content", "")

            # Store webpage content for later verification
            last_extracted_sources.append({
                "url": source_url,
                "content": page_content
            })

            extracted_content.append(
                f"""
URL: {source_url}

Full Content:
{page_content if page_content else "No content extracted."}
"""
            )

        print(
            "[DEBUG] Extracted sources saved:",
            len(last_extracted_sources)
        )

        return "\n".join(extracted_content)

    except requests.exceptions.RequestException as error:
        print("[TAVILY EXTRACT ERROR]:", repr(error))
        return f"Content extraction failed: {error}"


def retry_gemini_request(request_function, max_retries=3):
    """Retry Gemini requests when temporary errors occur."""

    for attempt in range(max_retries):
        try:
            return request_function()

        except Exception as error:
            error_message = str(error)

            if "503" in error_message or "429" in error_message:

                wait_time = 10 if "503" in error_message else 60

                print(
                    f"\n[Gemini temporarily unavailable]"
                    f" Retrying in {wait_time} seconds..."
                )

                time.sleep(wait_time)

            else:
                raise

    raise Exception("Gemini failed after multiple retries.")


def verify_claims(claims: list[str]) -> str:
    """Verify claims against extracted webpage content."""

    global last_extracted_sources

    print("\n[DEBUG] verify_claims() was called!")

    if not last_extracted_sources:
        return "Verification unavailable: No extracted sources found."

    if not claims:
        return "Verification unavailable: No claims provided."

    # Prepare source material
    source_text = ""

    for index, source in enumerate(last_extracted_sources, start=1):
        source_text += f"""
SOURCE {index}
URL: {source["url"]}

CONTENT:
{source["content"][:12000]}

-------------------------
"""

    prompt = f"""
You are a factual claim verification assistant.

Your task is to compare each claim against the
provided extracted webpage content.

CLAIMS:
{json.dumps(claims, indent=2)}

EXTRACTED SOURCES:
{source_text}

For each claim:

1. Check whether the source directly supports it.
2. Do not use outside knowledge.
3. Do not invent evidence.
4. Distinguish partial evidence from complete evidence.
5. If evidence is missing, mark it unsupported.

Return each claim with:

- claim
- status: Supported, Partially Supported, or Unsupported
- evidence
- source_url
- explanation

Return only valid JSON.
"""

    try:
        
        response = retry_gemini_request(
            lambda: client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json"
                )
            )
        )


        print("[DEBUG] Claim verification completed!")

        return response.text

    except Exception as error:
        print("[VERIFICATION ERROR]:", repr(error))
        return f"Claim verification failed: {error}"



# =====================================
# EXTRACT URLS FROM GEMINI ANSWER
# =====================================

def extract_urls(answer):

    urls = re.findall(r'https?://[^\s<>"\]]+', answer)

    cleaned_urls = []

    for url in urls:
        url = url.rstrip(".,;:!?)")
        cleaned_urls.append(url)

    return cleaned_urls



# =====================================
# VALIDATE CITATIONS
# =====================================


def validate_citations(answer):
    answer_urls = extract_urls(answer)

    # Remove duplicate URLs while preserving order
    answer_urls = list(dict.fromkeys(answer_urls))

    # Remove duplicate URLs from Tavily results too
    available_urls = list(dict.fromkeys(last_web_urls))

    verified_urls = []
    unverified_urls = []

    for url in answer_urls:
        if url in available_urls:
            verified_urls.append(url)
        else:
            unverified_urls.append(url)

    return verified_urls, unverified_urls



# =====================================
# LOCAL DOCUMENT SEARCH
# =====================================


# =====================================
# LOCAL DOCUMENT SEARCH
# =====================================

def search_documents(question: str) -> str:
    """Search text chunks and image descriptions in local documents."""

    print("\n[DEBUG] search_documents() function was called!")
    print("\n[Agent is searching local documents...]")

    if not document_chunks:
        return "No local documents are currently available."

    # Generate embedding for user's question
    result = client.models.embed_content(
        model="gemini-embedding-001",
        contents=question,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY"
        )
    )

    query_embedding = result.embeddings[0].values

    scores = []

    # Compare question with every document chunk
    for chunk in document_chunks:

        vector = chunk["embedding"]

        dot_product = sum(
            a * b for a, b in zip(query_embedding, vector)
        )

        magnitude1 = math.sqrt(
            sum(a * a for a in query_embedding)
        )

        magnitude2 = math.sqrt(
            sum(b * b for b in vector)
        )

        if magnitude1 == 0 or magnitude2 == 0:
            similarity = 0

        else:
            similarity = dot_product / (magnitude1 * magnitude2)

        scores.append({
            "source": chunk["source"],
            "chunk_number": chunk["chunk_number"],
            "content_type": chunk.get("content_type", "text"),
            "text": chunk["text"],
            "score": similarity
        })

    # Sort from highest to lowest similarity
    scores.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    # Select relevant chunks
    relevant_results = [
        item for item in scores
        if item["score"] >= 0.65
    ][:3]

    if not relevant_results:

        return (
            "No sufficiently relevant information was found "
            "in the local documents. Do not invent an answer."
        )

    # Prepare retrieved information
    formatted_results = []

    for item in relevant_results:

        if item["content_type"] == "image_ocr_and_description":
            content_label = "IMAGE DESCRIPTION + OCR TEXT"

        elif item["content_type"] == "image_description":
            content_label = "IMAGE DESCRIPTION"

        else:
            content_label = "DOCUMENT TEXT"

        formatted_results.append(
            f"""
Source: {item["source"]}
Content Type: {content_label}
Chunk: {item["chunk_number"]}
Similarity: {item["score"]:.4f}

Content:
{item["text"]}
"""
        )

    return "\n".join(formatted_results)




# =====================================
# HYBRID SEARCH
# =====================================

def search_both_sources(question: str) -> str:
    """Search both the internet and local documents."""

    print("\n[DEBUG] Hybrid search was called!")
    print("\n[Agent is searching BOTH sources...]")

    # Search the internet
    web_results = search_web(question)

    # Search local documents
    document_results = search_documents(question)

    # Combine both search results
    combined_results = f"""
================================
INTERNET SEARCH RESULTS
================================

{web_results}


================================
LOCAL DOCUMENT SEARCH RESULTS
================================

{document_results}
"""

    return combined_results




# =====================================
# INITIALIZE AI AGENT BACKEND
# =====================================

if not gemini_key or not tavily_key:
    raise ValueError(
        "API key missing. Check your .env file."
    )

# Connect to Gemini
client = genai.Client(api_key=gemini_key)

# Load document embeddings
document_chunks = load_document_embeddings()

print("Loaded document chunks:", len(document_chunks))


# =====================================
# CREATE CHAT SESSION
# =====================================

def create_chat(history=None):

    if history is None:
        history = []

    return client.chats.create(

        model="gemini-3.5-flash-lite",

        history=history,

        config=types.GenerateContentConfig(

           tools=[
            search_web,
            search_documents,
            search_both_sources,
            extract_web_content,
            get_current_datetime
            ],

            system_instruction="""

            You are an AI Research Assistant.

            TOOL SELECTION RULES:

            1. Answer general knowledge questions directly.

            2. Use search_web for recent information,
            latest developments, current facts,
            or internet research.

            3. Use search_documents when the user asks
            about information in local PDF or DOCX
            documents, including extracted image descriptions.

            4. Use search_both_sources when the user asks
            to compare or combine local documents and internet sources.

            5. If the user explicitly requests both sources,
            use search_both_sources.

            6. After searching the internet, use
            extract_web_content to retrieve the full content
            of the most relevant 2 to 3 webpages.

            7. Use the exact URLs returned by search_web.
            Never invent or modify URLs.

            8. Use extracted webpage content to check whether
            important factual claims are supported by sources.

            9. If webpage extraction fails, clearly mention
            that the source content could not be retrieved.

            10. When the user asks about the current date,
            day, time, or timezone, ALWAYS call
            get_current_datetime.

            Never guess the current date or time using
            your internal knowledge.

            Use the information returned by the tool
            to answer accurately.

            If the user asks about tomorrow, yesterday,
            or another relative date, calculate it using
            the date returned by get_current_datetime.


            """

        )

    )


# =====================================
# COMMAND-LINE INTERFACE
# =====================================

if __name__ == "__main__":

    chat = create_chat(load_memory())

    print("\n================================")
    print("       AI RESEARCH AGENT")
    print("================================")

    print("Gemini, Tavily, RAG and Hybrid Search are connected!")
    print("Type exit to stop.")

    while True:

        question = input("\nYou: ").strip()

        if question.lower() == "exit":
            print("\nAI Agent: Goodbye!")
            break

        if not question:
            continue

        try:

            last_extracted_sources.clear()

            response = retry_gemini_request(
                lambda: chat.send_message(question)
            )

            print("\nAI Agent:")
            print(response.text)

            verified_urls, unverified_urls = validate_citations(
                response.text
            )

            print("\nVerified URLs:", verified_urls)
            print("Unverified URLs:", unverified_urls)

            save_memory(chat.get_history())

            print("\n[Memory saved successfully]")

        except Exception as error:

            print("\nSomething went wrong:", error)
