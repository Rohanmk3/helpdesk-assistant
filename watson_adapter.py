"""Use IBM watsonx Assistant as the intent classifier.

watsonx Assistant understands the user's message and returns the matching
intents with confidence scores. The local app still owns the process
automation: ticket creation, ticket status and escalation to a human agent.

Setup: see "Run with IBM watsonx Assistant" in README.md.
Environment variables:
    WATSON_APIKEY          API key of the watsonx Assistant service instance
    WATSON_URL             service URL, e.g. https://api.au-syd.assistant.watson.cloud.ibm.com
    WATSON_ASSISTANT_ID    from Assistant settings > Assistant IDs and API details
    WATSON_ENVIRONMENT_ID  draft or live environment ID (Environments > settings > API details)
"""
import os

API_VERSION = "2024-08-25"


def _default_service():
    from ibm_cloud_sdk_core.authenticators import IAMAuthenticator
    from ibm_watson import AssistantV2

    service = AssistantV2(version=API_VERSION, authenticator=IAMAuthenticator(os.environ["WATSON_APIKEY"]))
    service.set_service_url(os.environ["WATSON_URL"])
    return service


class WatsonClassifier:
    """Sends each message to watsonx Assistant and returns its ranked intents."""

    def __init__(self, service=None, assistant_id=None, environment_id=None):
        self.service = service or _default_service()
        self.assistant_id = assistant_id or os.environ["WATSON_ASSISTANT_ID"]
        self.environment_id = environment_id or os.environ["WATSON_ENVIRONMENT_ID"]
        self.session_id = None

    def _ensure_session(self):
        if self.session_id is None:
            result = self.service.create_session(
                assistant_id=self.assistant_id, environment_id=self.environment_id
            ).get_result()
            self.session_id = result["session_id"]
        return self.session_id

    def ask(self, message):
        """Return the raw watsonx Assistant response for one user message."""
        return self.service.message(
            assistant_id=self.assistant_id,
            environment_id=self.environment_id,
            session_id=self._ensure_session(),
            input={"message_type": "text", "text": message, "options": {"alternate_intents": True}},
        ).get_result()

    def classify(self, message, top_n=3):
        """Return [(intent, confidence), ...] ranked by watsonx Assistant."""
        intents = self.ask(message).get("output", {}).get("intents", [])
        ranked = sorted(((i["intent"], float(i["confidence"])) for i in intents), key=lambda p: -p[1])
        return ranked[:top_n] or [("irrelevant", 0.0)]

    def close(self):
        if self.session_id is not None:
            self.service.delete_session(
                assistant_id=self.assistant_id, environment_id=self.environment_id, session_id=self.session_id
            )
            self.session_id = None
