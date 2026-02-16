import os
import pdfplumber
# --- FIX: Updated Import for 2026 LangChain Structure ---
from langchain_core.documents import Document  
# --------------------------------------------------------
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma

# GOD LEVEL CONFIGURATION
DATA_PATH = "knowledge_base/"
DB_PATH = "vector_db/"

print("[*] THE LIBRARIAN IS AWAKE. SCANNING DOCUMENTS...")

def create_vector_db():
    # 1. CHECK FOLDERS
    if not os.path.exists(DATA_PATH):
        os.makedirs(DATA_PATH)
        print(f"(!) ERROR: '{DATA_PATH}' folder was missing. I created it.")
        return

    # 2. LOAD PDFS MANUALLY (More Robust)
    documents = []
    pdf_files = [f for f in os.listdir(DATA_PATH) if f.endswith('.pdf')]
    
    if not pdf_files:
        print("(!) No PDF files found in 'knowledge_base'. Please add one.")
        return

    print(f"   > Found {len(pdf_files)} PDFs. Starting extraction...")

    for pdf_file in pdf_files:
        file_path = os.path.join(DATA_PATH, pdf_file)
        text_content = ""
        try:
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    # extract_text is much stronger than pypdf
                    page_text = page.extract_text()
                    if page_text:
                        text_content += page_text + "\n"
            
            # Check if we actually got text
            if len(text_content.strip()) < 10:
                print(f"     [!] WARNING: '{pdf_file}' seems empty or is an image scan. Skipping.")
                continue
                
            print(f"     [+] Successfully read '{pdf_file}' ({len(text_content)} chars).")
            
            # Create a LangChain Document manually
            doc = Document(page_content=text_content, metadata={"source": pdf_file})
            documents.append(doc)

        except Exception as e:
            print(f"     [!] ERROR reading '{pdf_file}': {e}")

    # CRITICAL STOP: Did we get anything?
    if len(documents) == 0:
        print("\n(!) CRITICAL FAILURE: No readable text found in any PDF.")
        print("    Solution: Ensure your PDFs allow you to highlight text with your mouse.")
        return

    # 3. CHUNK: Break text into manageable pieces
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    texts = text_splitter.split_documents(documents)
    print(f"   > Split into {len(texts)} knowledge chunks.")

    # 4. EMBED & STORE
    print("   > Vectorizing... (Using Mac Neural Engine)")
    try:
        # We explicitly use the Ollama model we pulled earlier
        embeddings = OllamaEmbeddings(model="nomic-embed-text")
        
        # Create DB
        db = Chroma.from_documents(texts, embeddings, persist_directory=DB_PATH)
        print(f"[*] KNOWLEDGE BASE BUILT SUCCESSFULLY AT {DB_PATH}")
        
    except Exception as e:
        print(f"(!) DATABASE ERROR: {e}")
        print("    Tip: Make sure Ollama is running! (Check top menu bar)")

if __name__ == "__main__":
    create_vector_db()