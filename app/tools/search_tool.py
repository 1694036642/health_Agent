from langchain_core.tools import tool

from app.rag import search_knowledge_text


@tool
def search_knowledge_base(query: str) -> str:
    """Search the medical knowledge base for information about diseases, symptoms,
    treatments, drug guidance, hospital information, and medical service pricing in Wuhan.

    Use this tool when the user asks medical questions, seeks health advice,
    inquires about hospitals/clinics in Wuhan, or asks about medical service costs.

    The knowledge base contains:
    - Medical Q&A records across departments (internal medicine, surgery, pediatrics, etc.)
    - Wuhan public hospital directory with addresses and levels
    - Wuhan medical service price catalog
    """
    return search_knowledge_text(query)
