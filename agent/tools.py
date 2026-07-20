import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import os
from langchain_core.tools import tool
from tavily import TavilyClient
from rag.retriever import retrieve_chunks
from dotenv import load_dotenv

load_dotenv()

tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

_active_collection: str | None = None

def set_active_collection(collection_name: str):
    global _active_collection
    _active_collection = collection_name

def get_active_collection() -> str | None:
    return _active_collection


@tool
def web_search(query: str) -> str:
    """
    Search the web for current information.
    Use this when the question requires up-to-date information,
    recent events, news, or anything not likely to be in an uploaded document.
    """
    try:
        response = tavily_client.search(
            query=query,
            max_results=5,
            search_depth="basic"
        )
        results = response.get("results", [])
        if not results:
            return "No results found for this query."

        formatted = []
        for r in results:
            formatted.append(f"Source: {r['url']}\nTitle: {r['title']}\nContent: {r['content']}")

        return "\n\n---\n\n".join(formatted)

    except Exception as e:
        return f"Web search failed: {str(e)}"


@tool
def search_document(query: str) -> str:
    """
    Search the uploaded PDF document for relevant information.
    Use this when the question is specifically about the document the user uploaded.
    Only use this if a document has been uploaded in this session.
    """
    if not _active_collection:
        return "No document has been uploaded yet. Ask the user to upload a PDF first."

    try:
        return retrieve_chunks(query, _active_collection)
    except Exception as e:
        return f"Document search failed: {str(e)}"


TOOLS = [web_search, search_document]