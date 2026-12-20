import argparse

from assistant import HelpdeskAssistant

parser = argparse.ArgumentParser(description="IT Helpdesk Assistant")
parser.add_argument("--watson", action="store_true", help="classify intents with IBM watsonx Assistant")
args = parser.parse_args()

classifier = None
if args.watson:
    from watson_adapter import WatsonClassifier

    classifier = WatsonClassifier()

bot = HelpdeskAssistant(classifier=classifier)
engine = "IBM watsonx Assistant" if args.watson else "local scikit-learn model"
print(f"IT Helpdesk Assistant using {engine} (type 'quit' to exit)")
try:
    while True:
        text = input("You: ").strip()
        if text.lower() in {"quit", "exit"}:
            break
        result = bot.respond(text)
        print(f"Bot: {result['reply']}  [{result['intent']}, {result['confidence']:.2f}]")
finally:
    if classifier is not None:
        classifier.close()
