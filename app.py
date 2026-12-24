import os
import uuid
from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer
import chromadb
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from dotenv import load_dotenv


class EmbeddingModel:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def embed(self, texts: List[str]) -> np.ndarray:
        return self.model.encode(texts, convert_to_numpy=True, show_progress_bar=True)


class RAGPipeline:
    def __init__(self, db_path: str = "./chroma_db", collection_name: str = "dsa_chunks"):
        self.embedder = EmbeddingModel()
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection = self.client.get_or_create_collection(name=collection_name)
        self.text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

    def ingest_pdf(self, pdf_path: str):
        """Load, chunk, embed, and store a PDF into ChromaDB."""
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()
        print(f"Loaded {len(documents)} pages from {pdf_path}")

        chunks = self.text_splitter.split_documents(documents)
        print(f"Split into {len(chunks)} chunks")

        texts = [chunk.page_content for chunk in chunks]
        embeddings = self.embedder.embed(texts)

        ids = [str(uuid.uuid4()) for _ in chunks]
        metadatas = []
        for chunk in chunks:
            meta = dict(chunk.metadata)
            meta["source_file"] = os.path.basename(pdf_path)
            metadatas.append(meta)

        self.collection.add(
            ids=ids,
            embeddings=embeddings.tolist(),
            documents=texts,
            metadatas=metadatas
        )
        print(f"Stored {len(chunks)} chunks. Total in collection: {self.collection.count()}")

    def query(self, query_text: str, n_results: int = 5):
        """Embed query and retrieve top matching chunks."""
        query_embedding = self.embedder.embed([query_text])
        results = self.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=n_results
        )
        return results


class Retriever:
    def __init__(self, rag_pipeline: RAGPipeline):
        self.rag = rag_pipeline

    def retrieve(self, query: str, k: int = 3):
        results = self.rag.query(query, n_results=k)
        docs = []
        for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
            docs.append({"content": doc, "metadata": meta, "distance": dist})
        return docs


def rag_simple(query: str, retriever: Retriever, llm, k: int = 3):
    # Step 1: Retrieve relevant documents
    retrieved_docs = retriever.retrieve(query, k)
    context = "\n\n".join(doc['content'] for doc in retrieved_docs) if retrieved_docs else "No relevant documents found."

    # Step 2: Build prompt
    prompt = f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"

    # Step 3: Call LLM
    response = llm.invoke(prompt)
    return response.content


if __name__ == "__main__":
    load_dotenv()
    groq_api_key = os.getenv("GROQ_API_KEY")

    llm = ChatGroq(
        api_key=groq_api_key,
        model_name="llama-3.3-70b-versatile",
        temperature=0.7,
        max_tokens=1048
    )

    rag = RAGPipeline()

    # Ingest a new PDF (run once per new PDF)
    # rag.ingest_pdf("dsa.pdf")

    retriever = Retriever(rag)
    answer = rag_simple("What is a binary search tree?", retriever, llm, k=5)
    print(answer)