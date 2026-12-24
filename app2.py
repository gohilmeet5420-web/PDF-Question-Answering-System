from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv

load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

llm = ChatGroq(api_key=groq_api_key, model_name="llama-3.3-70b-versatile", temperature=0.7, max_tokens=1048)


class Retriever:
    def __init__(self, rag_pipeline):
        self.rag = rag_pipeline

    def retrieve(self, query, k=3):
        results = self.rag.query(query, n_results=k)
        docs = []
        for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
            docs.append({"content": doc, "metadata": meta, "distance": dist})
        return docs


def rag_simple(query, retrieval, llm, k=3):
    # Step 1: Retrieve relevant documents
    retrieved_docs = retrieval.retrieve(query, k)
    context = "\n\n".join(doc['content'] for doc in retrieved_docs) if retrieved_docs else "No relevant documents found."

    # Step 2: Build prompt
    prompt = f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"

    # Step 3: Call LLM
    response = llm.invoke(prompt)
    return response.content


# Usage
retriever = Retriever(rag)  # rag is your RAGPipeline instance
answer = rag_simple("What is a binary search tree?", retriever, llm, k=3)
print(answer)