"""IT helpdesk assistant: intent classification plus process automation."""
import json
import sqlite3
from datetime import datetime
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

BASE = Path(__file__).parent
CONFIDENCE_THRESHOLD = 0.45


class TicketStore:
    """Stores tickets in SQLite so requests are tracked automatically."""

    def __init__(self, path=BASE / "tickets.db"):
        self.conn = sqlite3.connect(path)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS tickets ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, category TEXT, "
            "message TEXT, status TEXT, created_at TEXT)"
        )

    def create(self, category, message):
        cur = self.conn.execute(
            "INSERT INTO tickets (category, message, status, created_at) VALUES (?, ?, 'Open', ?)",
            (category, message, datetime.now().isoformat(timespec="seconds")),
        )
        self.conn.commit()
        return cur.lastrowid

    def recent(self, limit=3):
        return self.conn.execute(
            "SELECT id, category, status FROM tickets ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()


class HelpdeskAssistant:
    def __init__(self, intents_path=BASE / "data" / "intents.json", store=None, classifier=None):
        self.intents = json.loads(Path(intents_path).read_text())
        self.store = store or TicketStore()
        # Optional external classifier (e.g. WatsonClassifier); the local model is the default.
        self.classifier = classifier
        texts, labels = [], []
        for name, spec in self.intents.items():
            for example in spec["examples"]:
                texts.append(example)
                labels.append(name)
        self.model = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), lowercase=True),
            LogisticRegression(max_iter=1000, C=10),
        )
        self.model.fit(texts, labels)

    def classify(self, message, top_n=3):
        """Return the top intents with confidence scores."""
        if self.classifier is not None:
            return self.classifier.classify(message, top_n=top_n)
        probs = self.model.predict_proba([message])[0]
        ranked = sorted(zip(self.model.classes_, probs), key=lambda p: -p[1])
        return [(name, float(score)) for name, score in ranked[:top_n]]

    def respond(self, message):
        suggestions = self.classify(message)
        intent, confidence = suggestions[0]
        if confidence < CONFIDENCE_THRESHOLD:
            ticket_id = self.store.create("escalation", message)
            return {
                "intent": "escalate_to_agent",
                "confidence": confidence,
                "reply": f"I'm not sure I understood. I've passed this to a human agent (ticket #{ticket_id}).",
                "agent_suggestions": suggestions,
            }
        spec = self.intents.get(intent)
        if spec is None:  # intent the external classifier knows but this app does not
            ticket_id = self.store.create("escalation", message)
            return {
                "intent": "escalate_to_agent",
                "confidence": confidence,
                "reply": f"I've passed this to a human agent (ticket #{ticket_id}).",
                "agent_suggestions": suggestions,
            }
        reply = spec["reply"]
        if spec["action"] == "create_ticket":
            reply += f" Ticket #{self.store.create(intent, message)} created."
        elif spec["action"] == "list_tickets":
            rows = self.store.recent()
            reply += " " + ("; ".join(f"#{i} {c} ({s})" for i, c, s in rows) if rows else "none found.")
        return {"intent": intent, "confidence": confidence, "reply": reply, "agent_suggestions": suggestions}
