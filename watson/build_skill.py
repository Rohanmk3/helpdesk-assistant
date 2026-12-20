"""Build a watsonx Assistant dialog skill (JSON) from data/intents.json.

    python watson/build_skill.py

Writes watson/helpdesk-dialog-skill.json, which you upload in watsonx Assistant
so it is trained on exactly the same intents and examples as the local model.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def text_output(text):
    return {"generic": [{"response_type": "text", "values": [{"text": text}], "selection_policy": "sequential"}]}


def build(intents):
    nodes, previous = [], None
    for name, spec in intents.items():
        node = {"dialog_node": f"node_{name}", "title": name, "conditions": f"#{name}", "output": text_output(spec["reply"])}
        if previous:
            node["previous_sibling"] = previous
        nodes.append(node)
        previous = node["dialog_node"]
    nodes.append({
        "dialog_node": "anything_else", "title": "Anything else", "conditions": "anything_else",
        "previous_sibling": previous,
        "output": text_output("I'm not sure I understood. Let me pass this to a human agent."),
    })
    return {
        "name": "IT Helpdesk Assistant",
        "description": "Intents for the IT helpdesk assistant (generated from data/intents.json)",
        "language": "en",
        "intents": [{"intent": n, "examples": [{"text": e} for e in s["examples"]]} for n, s in intents.items()],
        "entities": [],
        "dialog_nodes": nodes,
        "counterexamples": [],
        "metadata": {"api_version": {"major_version": "v2", "minor_version": "2018-11-08"}},
        "learning_opt_out": False,
    }


if __name__ == "__main__":
    intents = json.loads((ROOT / "data" / "intents.json").read_text())
    out = ROOT / "watson" / "helpdesk-dialog-skill.json"
    out.write_text(json.dumps(build(intents), indent=2))
    print(f"Wrote {out.relative_to(ROOT)} ({len(intents)} intents)")
