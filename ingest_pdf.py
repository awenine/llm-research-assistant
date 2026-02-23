import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

# Load API Keys
load_dotenv()

def ingest_document(file_path):
    # 1. LOAD: Read the PDF
    print(f"Loading {file_path}...")
    loader = PyPDFLoader(file_path)
    data = loader.load()

    # 2. SPLIT: Break text into manageable chunks
    # We use 1000 characters with a small overlap so context isn't lost
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.split_documents(data)
    print(f"Split into {len(chunks)} chunks.")

    # 3. EMBED: Setup the "Filer" (Google's math model)
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

    # 4. STORE: Send to the Docker ChromaDB
    print("Storing in ChromaDB (Docker)...")
    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_data", # Matches your Docker volume
        collection_name="my_research_notes"
    )
    
    print("Success! PDF is indexed and ready.")

if __name__ == "__main__":
    # Replace with your actual PDF filename
    ingest_document("documents/ChristopherOwenResume-2026-02-07.pdf")