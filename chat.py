from assistant import HelpdeskAssistant

bot = HelpdeskAssistant()
print("IT Helpdesk Assistant (type 'quit' to exit)")
while True:
    text = input("You: ").strip()
    if text.lower() in {"quit", "exit"}:
        break
    result = bot.respond(text)
    print(f"Bot: {result['reply']}  [{result['intent']}, {result['confidence']:.2f}]")
