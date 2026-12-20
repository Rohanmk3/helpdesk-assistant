# IT Helpdesk Assistant

A conversational assistant that classifies IT support requests and automates the follow-up work.

## What it does
- Classifies a user's message into an intent (password reset, VPN issue, software request, ticket status, greeting, goodbye) using TF-IDF and Logistic Regression (scikit-learn).
- Automates the process: creates and tracks tickets in SQLite.
- Escalates low-confidence messages to a human agent and returns the top 3 suggested intents for the agent.
- Can use **IBM watsonx Assistant** as the intent classifier (`--watson`), while the app keeps doing the ticket automation and escalation.

## Run
    pip install -r requirements.txt
    python chat.py
    python -m pytest

## Project structure
    assistant.py        intent model, ticket store, response logic
    chat.py             command-line chat
    watson_adapter.py   IBM watsonx Assistant classifier (AssistantV2 API)
    orchestrate/        watsonx Orchestrate agent (YAML) and Python tools
    watson/             builds the watsonx Assistant dialog skill from intents.json
    data/intents.json   intents, example phrases, replies, actions
    test_assistant.py   unit tests
    test_watson_adapter.py  watsonx tests with a fake service (no credentials needed)

## Run with IBM watsonx Assistant
1. Create an IBM Cloud account and a **watsonx Assistant** instance on the free Lite plan.
2. Build the skill file from the same intents the local model uses:

       python watson/build_skill.py

3. In watsonx Assistant, create an assistant, turn on **Dialog** in the assistant settings,
   and upload `watson/helpdesk-dialog-skill.json` on the Dialog page. Wait for training to finish.
4. Collect the IDs and set them as environment variables (never commit them):
   - API key and URL: the service instance's **Manage** page in IBM Cloud
   - Assistant ID: Assistant settings > Assistant IDs and API details
   - Environment ID: Environments > Draft > settings > API details

       export WATSON_APIKEY=...  WATSON_URL=...  WATSON_ASSISTANT_ID=...  WATSON_ENVIRONMENT_ID=...
       # Windows PowerShell: $env:WATSON_APIKEY="..." (and so on)

5. Chat using watsonx Assistant for intent recognition:

       python chat.py --watson

## Run as a watsonx Orchestrate agent
The `orchestrate/` folder turns the helpdesk into an AI agent on IBM watsonx Orchestrate.
The agent calls four Python tools: `classify_it_request` (this project's ML model),
`create_ticket`, `get_recent_tickets` and `escalate_to_human_agent`.

    pip install ibm-watsonx-orchestrate
    # Orchestrate UI > profile menu > Settings > API details: copy the instance URL and create an API key
    orchestrate env add -n trial -u <instance-url> --activate      # paste the API key when asked
    orchestrate tools import -k python -f orchestrate/helpdesk_tools.py -r orchestrate/requirements.txt -p .
    orchestrate models list            # pick a model and put its name in helpdesk_agent.yaml (llm:)
    orchestrate agents import -f orchestrate/helpdesk_agent.yaml

Then open the agent in the Orchestrate UI and chat with it. Tickets are kept in the tool
sandbox's temp folder, so they may reset between sessions.

## Demo
<!-- Add a screenshot or a short video of `python chat.py --watson` here. -->
