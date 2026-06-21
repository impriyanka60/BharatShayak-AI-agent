"""
RAG-ready tool stubs for Bharat Sahayak.

Each tool is wired up with @tool so it can be passed directly to
`model.bind_tools(BHARAT_SAHAYAK_TOOLS)` once a vector store or
scheme database is connected.
"""

from typing import Optional

from langchain_core.tools import tool


@tool
def search_government_schemes(
    state: str,
    category: Optional[str] = None,
    intent: Optional[str] = None,
    income_range: Optional[str] = None,
) -> str:
    """
    Search for applicable government schemes based on citizen profile.
    Returns scheme names, eligibility criteria, and portal links.

    TODO: Replace stub with vector DB retrieval (e.g., pgvector / Chroma)
    seeded with scheme data from india.gov.in and state portals.
    """
    # Stub — replace with RAG retrieval
    return (
        f"[RAG stub] Searching schemes for state={state}, "
        f"category={category}, intent={intent}, income={income_range}"
    )


@tool
def get_office_details(
    state: str,
    district: Optional[str] = None,
    office_type: Optional[str] = None,
) -> str:
    """
    Get address and contact details for the relevant government office.

    TODO: Connect to a district-level office directory database.
    """
    return (
        f"[RAG stub] Office details for {office_type} in {district}, {state}"
    )


@tool
def check_scheme_eligibility(scheme_name: str, citizen_profile: dict) -> str:
    """
    Check whether a citizen's profile meets a scheme's eligibility rules.

    TODO: Connect to a structured eligibility rules engine or RAG corpus.
    """
    return f"[RAG stub] Eligibility check for '{scheme_name}'"


@tool
def get_required_documents(scheme_name: str, state: Optional[str] = None) -> str:
    """
    Return the document checklist for a given scheme or certificate type.

    TODO: Connect to scheme document database.
    """
    return f"[RAG stub] Document checklist for '{scheme_name}' in {state}"


# Export list — passed to model.bind_tools() when enabling tool use
BHARAT_SAHAYAK_TOOLS = [
    search_government_schemes,
    get_office_details,
    check_scheme_eligibility,
    get_required_documents,
]
