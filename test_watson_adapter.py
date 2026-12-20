"""Tests for the watsonx Assistant integration, using a fake service (no IBM credentials needed)."""
import tempfile
from pathlib import Path

from assistant import HelpdeskAssistant, TicketStore
from watson_adapter import WatsonClassifier


class _Result:
    def __init__(self, data):
        self.data = data

    def get_result(self):
        return self.data


class FakeAssistantV2:
    """Mimics ibm_watson.AssistantV2: create_session, message, delete_session."""

    def __init__(self, intents):
        self.intents = intents
        self.calls = []

    def create_session(self, assistant_id, environment_id):
        self.calls.append(("create_session", assistant_id, environment_id))
        return _Result({"session_id": "s-1"})

    def message(self, assistant_id, environment_id, session_id, input):
        self.calls.append(("message", session_id, input["text"]))
        return _Result({"output": {"intents": self.intents, "generic": []}})

    def delete_session(self, assistant_id, environment_id, session_id):
        self.calls.append(("delete_session", session_id))


def make(intents):
    fake = FakeAssistantV2(intents)
    return fake, WatsonClassifier(service=fake, assistant_id="a-1", environment_id="e-1")


def make_bot(classifier):
    return HelpdeskAssistant(store=TicketStore(Path(tempfile.mkdtemp()) / "t.db"), classifier=classifier)


def test_classify_ranks_watson_intents():
    _, wc = make([{"intent": "vpn_issue", "confidence": 0.3}, {"intent": "password_reset", "confidence": 0.9}])
    assert wc.classify("locked out") == [("password_reset", 0.9), ("vpn_issue", 0.3)]


def test_session_created_once_and_closed():
    fake, wc = make([{"intent": "greeting", "confidence": 0.95}])
    wc.classify("hi")
    wc.classify("hello")
    wc.close()
    names = [c[0] for c in fake.calls]
    assert names.count("create_session") == 1 and names[-1] == "delete_session"
    assert fake.calls[0] == ("create_session", "a-1", "e-1")


def test_watson_intent_drives_ticket_automation():
    _, wc = make([{"intent": "password_reset", "confidence": 0.92}])
    result = make_bot(wc).respond("I forgot my password")
    assert result["intent"] == "password_reset" and "Ticket #1" in result["reply"]


def test_low_watson_confidence_escalates():
    _, wc = make([{"intent": "vpn_issue", "confidence": 0.2}])
    assert make_bot(wc).respond("what is the weather on mars")["intent"] == "escalate_to_agent"


def test_no_intent_from_watson_escalates():
    _, wc = make([])
    assert make_bot(wc).respond("asdfgh")["intent"] == "escalate_to_agent"
