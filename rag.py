from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq

load_dotenv()

BASE = Path(__file__).parent
PDF_PATH = str(BASE / "policy.pdf")
DB_PATH = str(BASE / "chroma_db")

emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)


def build_index():
    """Run once: read PDF -> split into chunks -> embed -> save in Chroma."""
    docs = PyPDFLoader(PDF_PATH).load()
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=800, chunk_overlap=100
    ).split_documents(docs)
    Chroma.from_documents(chunks, emb, persist_directory=DB_PATH)
    print(f"Indexed {len(chunks)} chunks")


def search_policy(question: str) -> str:
    """Find the best chunks and let the LLM answer from them."""
    db = Chroma(persist_directory=DB_PATH, embedding_function=emb)
    hits = db.as_retriever(search_kwargs={"k": 3}).invoke(question)
    context = "\n\n".join(h.page_content for h in hits)
    prompt = (
        "Answer ONLY from the policy text below. "
        "If the answer is not there, say you don't know.\n\n"
        f"Policy text:\n{context}\n\nQuestion: {question}"
    )
    return llm.invoke(prompt).content


if __name__ == "__main__":
    build_index()
    print(search_policy("What does the policy say about chronic conditions?"))