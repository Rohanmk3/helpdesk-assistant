import tempfile
from pathlib import Path

from assistant import HelpdeskAssistant, TicketStore


def make_bot():
    return HelpdeskAssistant(store=TicketStore(Path(tempfile.mkdtemp()) / "t.db"))


def test_password_reset_creates_ticket():
    result = make_bot().respond("I forgot my password and I am locked out")
    assert result["intent"] == "password_reset"
    assert "Ticket #1" in result["reply"]


def test_vpn_intent():
    assert make_bot().respond("my vpn will not connect")["intent"] == "vpn_issue"


def test_unknown_message_escalates():
    result = make_bot().respond("what is the weather on mars")
    assert result["intent"] == "escalate_to_agent"
    assert len(result["agent_suggestions"]) == 3


def test_ticket_status_lists_tickets():
    bot = make_bot()
    bot.respond("reset my password")
    assert "#1" in bot.respond("check my ticket status")["reply"]
