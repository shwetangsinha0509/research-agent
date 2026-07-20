import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

from rag.ingestor import get_vectorstore


def retrieve_chunks(question: str, collection_name: str, top_k: int = 5) -> str:
    """
    Fetch top_k relevant chunks from ChromaDB for a given question.
    Returns a single string — the agent reads this as tool output.

    Why this is different from Project 1:
    - Project 1: retriever.py built a full chain and called the LLM itself
    - Project 2: retriever.py only fetches chunks and returns them as text
      The agent (LangGraph) decides when to call this and passes results to the LLM
      The LLM call happens inside the agent loop, not here
    """
    vectorstore = get_vectorstore(collection_name)

    results = vectorstore.similarity_search(question, k=top_k)

    if not results:
        return "No relevant information found in the uploaded document."

    chunks_text = "\n\n---\n\n".join([
        f"[Page {doc.metadata.get('page', '?')}]: {doc.page_content}"
        for doc in results
    ])

    return chunks_text