"""Optional: send messages to an IBM watsonx Assistant instance.

Setup (after you create a free IBM Cloud account and an Assistant):
    pip install ibm-watson
    set WATSON_APIKEY, WATSON_URL and WATSON_ASSISTANT_ID as environment variables
"""
import os

from ibm_watson import AssistantV2
from ibm_cloud_sdk_core.authenticators import IAMAuthenticator


def ask_watson(message, session_id=None):
    assistant = AssistantV2(
        version="2023-06-15",
        authenticator=IAMAuthenticator(os.environ["WATSON_APIKEY"]),
    )
    assistant.set_service_url(os.environ["WATSON_URL"])
    assistant_id = os.environ["WATSON_ASSISTANT_ID"]
    if session_id is None:
        session_id = assistant.create_session(assistant_id=assistant_id).get_result()["session_id"]
    response = assistant.message(
        assistant_id=assistant_id,
        session_id=session_id,
        input={"message_type": "text", "text": message},
    ).get_result()
    texts = [r["text"] for r in response["output"]["generic"] if r["response_type"] == "text"]
    return " ".join(texts), session_id
