# IT Helpdesk Assistant

A conversational assistant that classifies IT support requests and automates the follow-up work.

## What it does
- Classifies a user's message into an intent (password reset, VPN issue, software request, ticket status, greeting, goodbye) using TF-IDF and Logistic Regression (scikit-learn).
- Automates the process: creates and tracks tickets in SQLite.
- Escalates low-confidence messages to a human agent and returns the top 3 suggested intents for the agent.
- `watson_adapter.py` is an optional connector for IBM watsonx Assistant.

## Run
    pip install -r requirements.txt
    python chat.py
    python -m pytest

## Project structure
    assistant.py        intent model, ticket store, response logic
    chat.py             command-line chat
    watson_adapter.py   optional IBM watsonx Assistant connector
    data/intents.json   intents, example phrases, replies, actions
    test_assistant.py   unit tests
