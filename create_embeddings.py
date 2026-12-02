
import os
import json
import time
import shutil

from PIL import Image
from google import genai
from google.genai import types
from dotenv import load_dotenv

from read_documents import (
    read_all_documents,
    extract_all_images
)


# ==========================================
# 1. CONNECT TO GEMINI
# ==========================================

load_dotenv()

gemini_key = os.getenv("GEMINI_API_KEY")

if not gemini_key:
    raise ValueError("GEMINI_API_KEY not found in .env")

client = genai.Client(api_key=gemini_key)


# ==========================================
# 2. CONVERT IMAGES TO JPEG
# ==========================================

def convert_image_to_jpeg(image_path):

    output_folder = "converted_images"

    os.makedirs(output_folder, exist_ok=True)

    relative_path = os.path.relpath(
        image_path,
        "extracted_images"
    )

    output_path = os.path.join(
        output_folder,
        os.path.splitext(relative_path)[0] + ".jpg"
    )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    image = Image.open(image_path)
    image = image.convert("RGB")
    image.save(output_path, "JPEG", quality=95)

    return output_path


# ==========================================
# 3. GENERATE IMAGE DESCRIPTIONS + OCR
# ==========================================

def generate_image_descriptions():

    extracted_folder = "extracted_images"

    image_chunks = []

    supported_extensions = (
        ".jpg", ".jpeg", ".png",
        ".webp", ".jp2", ".bmp", ".tiff"
    )

    if not os.path.exists(extracted_folder):
        print("No extracted_images folder found.")
        return image_chunks

    for root, dirs, files in os.walk(extracted_folder):

        for filename in files:

            if not filename.lower().endswith(supported_extensions):
                continue

            image_path = os.path.join(root, filename)

            try:

                print("\nAnalyzing image:", image_path)

                jpeg_path = convert_image_to_jpeg(image_path)

                with open(jpeg_path, "rb") as image_file:
                    image_bytes = image_file.read()

                image_part = types.Part.from_bytes(
                    data=image_bytes,
                    mime_type="image/jpeg"
                )

                prompt = """
                Analyze this image carefully.

                PART 1: IMAGE DESCRIPTION
                Describe visible objects, people, places,
                diagrams and important visual details.

                PART 2: TEXT EXTRACTION (OCR)
                Read and transcribe all visible text.
                Preserve the original wording.
                Keep headings, paragraphs and labels organized.
                Do not summarize or rewrite the extracted text.
                Mark unclear words as [unclear].
                If there is no visible text, write:
                No readable text found.

                Do not invent missing words or details.
                Separate image description from extracted text.
                Prioritize accurate text extraction for scanned pages.
                """

                response = None

                for attempt in range(3):

                    try:

                        response = client.models.generate_content(
                            model="gemini-3.5-flash-lite",
                            contents=[
                                prompt,
                                image_part
                            ]
                        )

                        break

                    except Exception as error:

                        print(
                            f"Attempt {attempt + 1} failed:",
                            error
                        )

                        if attempt < 2:
                            wait_time = 5 * (2 ** attempt)
                            print(f"Retrying after {wait_time} seconds...")
                            time.sleep(wait_time)

                if response is None:
                    print("Image analysis failed after 3 attempts.")
                    continue

                description = response.text

                if not description:
                    print("No description generated.")
                    continue

                image_chunks.append({
                    "source": image_path,
                    "chunk_number": 1,
                    "content_type": "image_ocr_and_description",
                    "text": description
                })

                print("Image description and OCR generated successfully.")

            except Exception as error:

                print("Image processing failed:", error)

    return image_chunks


# ==========================================
# 4. GENERATE TEXT EMBEDDINGS
# ==========================================


def generate_embeddings(all_chunks):

    # Send more chunks in each API request
    batch_size = 50

    for start in range(0, len(all_chunks), batch_size):

        batch = all_chunks[start:start + batch_size]

        contents = [
            types.Content(
                parts=[types.Part.from_text(text=chunk["text"])]
            )
            for chunk in batch
        ]

        # Retry if Gemini rate limit is exceeded
        for attempt in range(4):

            try:
                result = client.models.embed_content(
                    model="gemini-embedding-001",
                    contents=contents,
                    config=types.EmbedContentConfig(
                        task_type="RETRIEVAL_DOCUMENT"
                    )
                )

                break

            except Exception as error:

                error_message = str(error)

                if (
                    "429" in error_message
                    or "RESOURCE_EXHAUSTED" in error_message
                ):

                    if attempt < 3:
                        wait_time = 60 * (attempt + 1)

                        print(
                            f"Rate limit reached. "
                            f"Waiting {wait_time} seconds..."
                        )

                        time.sleep(wait_time)

                    else:
                        raise

                else:
                    raise

        for chunk, embedding_result in zip(
            batch,
            result.embeddings
        ):

            chunk["embedding"] = embedding_result.values

        print(
            f"Processed "
            f"{min(start + batch_size, len(all_chunks))}"
            f" / {len(all_chunks)} chunks"
        )

    return all_chunks


# ==========================================
# 5. PROCESS ALL UPLOADED DOCUMENTS
# ==========================================

def process_all_documents():

    os.makedirs("documents", exist_ok=True)

    # Remove old generated images so deleted/replaced
    # documents do not leave stale image descriptions.
    for folder in ("extracted_images", "converted_images"):

        if os.path.exists(folder):
            shutil.rmtree(folder)

    print("\nReading text documents...")

    all_chunks = read_all_documents()

    print("\nTotal text chunks:", len(all_chunks))

    print("\nExtracting images from documents...")

    all_images = extract_all_images()

    print("\nTotal extracted images:", len(all_images))

    print("\nGenerating image descriptions and OCR...")

    image_chunks = generate_image_descriptions()

    print("\nTotal image descriptions:", len(image_chunks))

    # Combine text and image content
    all_chunks.extend(image_chunks)

    if not all_chunks:
        raise ValueError(
            "No readable text or images found in the documents."
        )

    print("\nGenerating embeddings...")

    all_chunks = generate_embeddings(all_chunks)

    with open("embeddings.json", "w", encoding="utf-8") as file:

        json.dump(
            all_chunks,
            file,
            ensure_ascii=False
        )

    print("\n================================")
    print("DOCUMENT PROCESSING COMPLETE")
    print("================================")

    print("Total chunks:", len(all_chunks))
    print("Text chunks:", len(all_chunks) - len(image_chunks))
    print("Image descriptions:", len(image_chunks))

    return all_chunks


# ==========================================
# RUN DIRECTLY FROM TERMINAL
# ==========================================

if __name__ == "__main__":

    process_all_documents()
