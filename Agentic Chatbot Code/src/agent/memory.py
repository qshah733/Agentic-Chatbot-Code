from typing import Dict, Any, List


def new_memory() -> Dict[str, Any]:
    return {
        "chat_history": [],      # [{"role":"user"/"assistant", "content": "..."}]
        "decision_log": [],      # tool calls, errors, retries
        "dataset_notes": {},     # optional: schema notes, assumptions
        "user_prefs": {},        # optional preferences
    }


def add_message(memory: Dict[str, Any], role: str, content: str) -> None:
    memory["chat_history"].append({"role": role, "content": content})
    # Keep last 30 messages
    memory["chat_history"] = memory["chat_history"][-30:]


def add_decision(memory: Dict[str, Any], item: Dict[str, Any]) -> None:
    memory["decision_log"].append(item)
    memory["decision_log"] = memory["decision_log"][-100:]


def recent_messages(memory: Dict[str, Any], n: int = 10) -> List[Dict[str, str]]:
    return memory.get("chat_history", [])[-n:]
