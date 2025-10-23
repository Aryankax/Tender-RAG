import fitz  # PyMuPDF
import pytesseract
from PIL import Image
import io
from sentence_transformers import SentenceTransformer
import faiss
import google.generativeai as genai

# --------------------------
# 1. Load the SBERT/E5 model
# --------------------------
model = SentenceTransformer("intfloat/e5-base-v2")

# --------------------------
# 2. Configure Gemini API
# --------------------------
genai.configure(api_key="AIzaSyBGgNfM1jsxnj5SnxgpJxLxZn-nNMg5B5Q")  # 🔑 Replace with your Gemini API key

# --------------------------
# 3. Point pytesseract to installed exe (Windows)
# --------------------------
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
# ↑ Adjust this path if your installation is in another folder

# --------------------------
# 4. OCR function for scanned pages
# --------------------------
def ocr_page(page):
    """Extract text from a page image using Tesseract OCR"""
    pix = page.get_pixmap()
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    text = pytesseract.image_to_string(img, lang="eng")
    return text.strip()

# --------------------------
# 5. Extract text (hybrid: normal + OCR fallback)
# --------------------------
def extract_text_blocks(pdf_path, use_ocr=True):
    doc = fitz.open(pdf_path)
    blocks = []

    for page_num, page in enumerate(doc, start=1):
        # Try normal extraction first
        page_blocks = page.get_text("blocks")
        page_texts = [b[4].strip() for b in page_blocks if b[4].strip()]

        if page_texts:
            for txt in page_texts:
                blocks.append({"page": page_num, "text": txt})
        elif use_ocr:
            # Fallback to OCR if no text
            ocr_text = ocr_page(page)
            if ocr_text:
                blocks.append({"page": page_num, "text": ocr_text})

    return blocks

# --------------------------
# 6. Chunk smarter (by block instead of fixed words)
# --------------------------
def chunk_blocks(blocks, max_words=300):
    chunks = []
    current_chunk = []
    word_count = 0

    for block in blocks:
        words = block["text"].split()
        if word_count + len(words) > max_words:
            if current_chunk:
                chunks.append(" ".join(current_chunk))
                current_chunk = []
                word_count = 0
        current_chunk.append(block["text"])
        word_count += len(words)

    if current_chunk:
        chunks.append(" ".join(current_chunk))
    return chunks

# --------------------------
# 7. Create embeddings
# --------------------------
def create_embeddings(chunks):
    embeddings = model.encode(
        [f"passage: {chunk}" for chunk in chunks],  # E5 expects "passage:" prefix
        convert_to_numpy=True,
        show_progress_bar=True
    )
    return embeddings

# --------------------------
# 8. Store in FAISS
# --------------------------
def store_in_faiss(embeddings):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return index

# --------------------------
# 9. Search top chunks
# --------------------------
def search(query, index, chunks, top_k=5):
    query_embedding = model.encode([f"query: {query}"], convert_to_numpy=True)
    D, I = index.search(query_embedding, top_k)
    return [chunks[i] for i in I[0]]

# --------------------------
# 10. Ask Gemini using retrieved chunks
# --------------------------
def ask_gemini(query, index, chunks, top_k=5):
    retrieved_chunks = search(query, index, chunks, top_k)
    context = "\n\n---\n\n".join(retrieved_chunks)

    prompt = f"""
    You are an AI assistant helping extract exact information from tender documents. 
    Do not hallucinate. If the answer is not present in the retrieved context, say "Not found in the provided context."

    Question: {query}

    Retrieved Tender Context:
    {context}

    Answer strictly based on the context above. If there is a list or table of items, reproduce it as text.
    """

    response = genai.GenerativeModel("gemini-2.5-pro").generate_content(prompt)
    return response.text

# --------------------------
# 11. Chat Loop
# --------------------------
if __name__ == "__main__":
    pdf_path = "atc.pdf"   # 📄 Replace with your PDF
    print("📄 Extracting text blocks from PDF (with OCR fallback)...")
    blocks = extract_text_blocks(pdf_path)

    print("✂️ Chunking blocks...")
    chunks = chunk_blocks(blocks)

    print("🔎 Creating embeddings...")
    embeddings = create_embeddings(chunks)

    print("💾 Storing in FAISS...")
    index = store_in_faiss(embeddings)

    print("\n✅ Chat is ready! Ask your questions (type 'exit' to quit).\n")

    while True:
        query = input("❓ You: ")
        if query.lower() in ["exit", "quit", "bye"]:
            print("👋 Exiting chat. Goodbye!")
            break

        answer = ask_gemini(query, index, chunks)
        print("🤖 Gemini:", answer)
        print("-" * 50)
