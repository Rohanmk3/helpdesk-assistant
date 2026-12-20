"""watsonx Orchestrate tools for the IT Helpdesk Assistant.

Import from the project root so the tools can use assistant.py and data/intents.json:

    orchestrate tools import -k python -f orchestrate/helpdesk_tools.py \
        -r orchestrate/requirements.txt -p .
"""
import tempfile
from pathlib import Path

from ibm_watsonx_orchestrate.agent_builder.tools import tool

from assistant import CONFIDENCE_THRESHOLD, HelpdeskAssistant, TicketStore

# Hosted tools run in a sandbox, so tickets are kept in the temp folder.
_DB = Path(tempfile.gettempdir()) / "helpdesk_tickets.db"
_bot = None


def _get_bot():
    global _bot
    if _bot is None:
        _bot = HelpdeskAssistant(store=TicketStore(_DB))
    return _bot


@tool
def classify_it_request(message: str) -> dict:
    """Classify an IT support message with the helpdesk machine learning model.

    Args:
        message (str): The user's message, exactly as they wrote it.

    Returns:
        dict: The top intent, its confidence, whether it is confident enough to automate,
        and the top 3 suggested intents for a human agent.
    """
    suggestions = [(str(i), float(c)) for i, c in _get_bot().classify(message)]
    intent, confidence = suggestions[0]
    return {
        "intent": intent,
        "confidence": round(confidence, 2),
        "confident": confidence >= CONFIDENCE_THRESHOLD,
        "suggestions": [{"intent": i, "confidence": round(c, 2)} for i, c in suggestions],
    }


@tool
def create_ticket(category: str, description: str) -> dict:
    """Create an IT support ticket.

    Args:
        category (str): Ticket category, for example password_reset, vpn_issue or software_request.
        description (str): Short description of the user's problem.

    Returns:
        dict: The new ticket ID and its status.
    """
    ticket_id = _get_bot().store.create(category, description)
    return {"ticket_id": ticket_id, "category": category, "status": "Open"}


@tool
def get_recent_tickets(limit: int = 3) -> list:
    """List the most recent IT support tickets with their status.

    Args:
        limit (int): How many tickets to return (default 3).

    Returns:
        list: Tickets with id, category and status, newest first.
    """
    rows = _get_bot().store.recent(limit)
    return [{"ticket_id": i, "category": c, "status": s} for i, c, s in rows]


@tool
def escalate_to_human_agent(description: str, suggested_intents: str) -> dict:
    """Hand an unclear request to a human support agent.

    Args:
        description (str): The user's message.
        suggested_intents (str): The top suggested intents from classify_it_request, comma separated.

    Returns:
        dict: The escalation ticket ID for the human agent.
    """
    ticket_id = _get_bot().store.create("escalation", f"{description} | suggested: {suggested_intents}")
    return {"ticket_id": ticket_id, "status": "Escalated to human agent"}
