
import os
import json
import math

from google import genai
from google.genai import types
from dotenv import load_dotenv


# Load API key
load_dotenv()

gemini_key = os.getenv("GEMINI_API_KEY")

client = genai.Client(api_key=gemini_key)


# Load saved document embeddings
with open("embeddings.json", "r", encoding="utf-8") as file:
    all_chunks = json.load(file)


# Generate embedding for user's question
def generate_query_embedding(question):

    result = client.models.embed_content(
        model="gemini-embedding-001",
        contents=question,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY"
        )
    )

    return result.embeddings[0].values


# Calculate cosine similarity
def cosine_similarity(vector1, vector2):

    dot_product = sum(
        a * b for a, b in zip(vector1, vector2)
    )

    magnitude1 = math.sqrt(sum(a * a for a in vector1))
    magnitude2 = math.sqrt(sum(b * b for b in vector2))

    if magnitude1 == 0 or magnitude2 == 0:
        return 0

    return dot_product / (magnitude1 * magnitude2)


# Find relevant document chunks
def search_chunks(question, top_k=3):

    query_embedding = generate_query_embedding(question)

    scores = []

    for chunk in all_chunks:

        score = cosine_similarity(
            query_embedding,
            chunk["embedding"]
        )

        scores.append({
            "source": chunk["source"],
            "chunk_number": chunk["chunk_number"],
            "text": chunk["text"],
            "score": score
        })

    scores.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return scores[:top_k]


# Generate answer using retrieved document chunks
def generate_answer(question, results):

    # Prepare document context
    context = ""

    for index, result in enumerate(results, start=1):

        context += f"""
Document {index}
Source: {result["source"]}
Chunk number: {result["chunk_number"]}

Content:
{result["text"]}

"""

    prompt = f"""
You are an AI Research Assistant.

Answer the user's question using ONLY the information
provided in the document context below.

Rules:
1. Do not use outside knowledge.
2. Do not invent facts.
3. If the documents do not contain the answer,
   clearly say that the information was not found.
4. Explain the answer in simple language.
5. Mention which document the information came from.

DOCUMENT CONTEXT:

{context}

USER QUESTION:

{question}
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text


# Main program
while True:

    question = input("\nAsk a question about your documents: ")

    if question.lower() == "exit":
        print("Goodbye!")
        break

    if not question.strip():
        continue

    # Step 1: Retrieve relevant chunks
    results = search_chunks(question)

    # Step 2: Generate answer from retrieved chunks
    answer = generate_answer(question, results)

    print("\n================================")
    print("AI RESEARCH AGENT ANSWER")
    print("================================")

    print(answer)

    print("\n================================")
    print("RETRIEVED SOURCES")
    print("================================")

    for result in results:

        print(
            result["source"],
            "| Chunk:",
            result["chunk_number"],
            "| Score:",
            round(result["score"], 4)
        )
