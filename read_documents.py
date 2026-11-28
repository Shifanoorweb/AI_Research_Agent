
import os
import zipfile
import pymupdf
from pypdf import PdfReader
from docx import Document

# Folder containing our documents
DOCUMENTS_FOLDER = "documents"


# Read text from PDF
def read_pdf(file_path):
    reader = PdfReader(file_path)

    extracted_text = ""

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""

        extracted_text += (
            f"\n--- Page {page_number} ---\n"
            + page_text
        )

    return extracted_text


# Read text from Word document
def read_docx(file_path):
    document = Document(file_path)

    extracted_text = ""

    # Read paragraphs
    for paragraph in document.paragraphs:
        if paragraph.text.strip():
            extracted_text += paragraph.text + "\n"

    # Read tables
    for table in document.tables:
        for row in table.rows:
            row_text = []

            for cell in row.cells:
                row_text.append(cell.text)

            extracted_text += " | ".join(row_text) + "\n"

    return extracted_text



# Folder where extracted images will be saved
IMAGES_FOLDER = "extracted_images"


# Extract images from PDF

# Extract embedded images and scanned PDF pages
def extract_pdf_images(file_path, filename):

    reader = PdfReader(file_path)
    extracted_images = []

    document_name = os.path.splitext(filename)[0]
    output_folder = os.path.join(IMAGES_FOLDER, document_name)

    os.makedirs(output_folder, exist_ok=True)

    # PART 1: Extract images already embedded in the PDF
    for page_number, page in enumerate(reader.pages, start=1):

        try:
            page_images = page.images

            for image_number, image in enumerate(page_images, start=1):

                image_name = f"page_{page_number}_image_{image_number}_{image.name}"
                image_path = os.path.join(output_folder, image_name)

                with open(image_path, "wb") as file:
                    file.write(image.data)

                extracted_images.append({
                    "source": filename,
                    "page_number": page_number,
                    "image_number": image_number,
                    "path": image_path
                })

                print("Extracted:", image_path)

        except Exception as error:
            print(f"Could not extract images from page {page_number}: {error}")

    # PART 2: Detect scanned pages and convert them into images
    try:
        pdf_document = pymupdf.open(file_path)

        for page_number, page in enumerate(pdf_document, start=1):

            page_text = page.get_text("text").strip()

            # If a page has very little extractable text,
            # treat it as a possible scanned page.
            if len(page_text) < 30:

                image_name = f"page_{page_number}_ocr.png"
                image_path = os.path.join(output_folder, image_name)

                pixmap = page.get_pixmap(
                    matrix=pymupdf.Matrix(2, 2),
                    alpha=False
                )

                pixmap.save(image_path)

                extracted_images.append({
                    "source": filename,
                    "page_number": page_number,
                    "content_type": "scanned_page",
                    "path": image_path
                })

                print("Scanned page converted:", image_path)

        pdf_document.close()

    except Exception as error:
        print("Could not process scanned PDF pages:", error)

    return extracted_images



# Extract images from Word document
def extract_docx_images(file_path, filename):

    extracted_images = []

    document_name = os.path.splitext(filename)[0]
    output_folder = os.path.join(IMAGES_FOLDER, document_name)

    os.makedirs(output_folder, exist_ok=True)

    with zipfile.ZipFile(file_path, "r") as docx_file:

        image_number = 0

        for item in docx_file.namelist():

            if item.startswith("word/media/"):

                image_number += 1

                image_name = os.path.basename(item)
                image_path = os.path.join(
                    output_folder,
                    f"image_{image_number}_{image_name}"
                )

                with open(image_path, "wb") as file:
                    file.write(docx_file.read(item))

                extracted_images.append({
                    "source": filename,
                    "image_number": image_number,
                    "path": image_path
                })

                print("Extracted:", image_path)

    return extracted_images


# Extract images from all PDF and DOCX documents
def extract_all_images():

    all_images = []

    os.makedirs(IMAGES_FOLDER, exist_ok=True)

    for filename in os.listdir(DOCUMENTS_FOLDER):

        file_path = os.path.join(DOCUMENTS_FOLDER, filename)

        print("\n================================")
        print("Extracting images from:", filename)
        print("================================")

        if filename.lower().endswith(".pdf"):

            images = extract_pdf_images(file_path, filename)

        elif filename.lower().endswith(".docx"):

            images = extract_docx_images(file_path, filename)

        else:
            continue

        all_images.extend(images)

        print("Images extracted:", len(images))

    return all_images



# Split document text into smaller chunks
def split_into_chunks(text, chunk_size=500, overlap=50):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# Read all documents and create chunks
def read_all_documents():

    all_chunks = []

    for filename in os.listdir(DOCUMENTS_FOLDER):

        file_path = os.path.join(DOCUMENTS_FOLDER, filename)

        print("\n================================")
        print("Reading:", filename)
        print("================================")

        if filename.lower().endswith(".pdf"):
            text = read_pdf(file_path)

        elif filename.lower().endswith(".docx"):
            text = read_docx(file_path)

        else:
            print("Unsupported file type. Skipping.")
            continue

        # Split extracted text into chunks
        chunks = split_into_chunks(text)

        # Save each chunk with its source information
        for chunk_number, chunk in enumerate(chunks, start=1):

            all_chunks.append({
                "source": filename,
                "chunk_number": chunk_number,
                "text": chunk
            })

        print("Total characters:", len(text))
        print("Total chunks:", len(chunks))

        if chunks:
            print("\nFirst chunk preview:")
            print(chunks[0][:300])

    return all_chunks


# Start program only when this file is run directly

# Start program only when this file is run directly
if __name__ == "__main__":

    all_chunks = read_all_documents()

    print("\n================================")
    print("DOCUMENT PROCESSING COMPLETE")
    print("================================")
    print("Total chunks from all documents:", len(all_chunks))

    # Extract images
    print("\nStarting image extraction...")

    all_images = extract_all_images()

    print("\n================================")
    print("IMAGE EXTRACTION COMPLETE")
    print("================================")
    print("Total images extracted:", len(all_images))
