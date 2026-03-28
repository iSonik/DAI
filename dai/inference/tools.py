
import json
import re
import sys

from dai.memory.retriever import search_memory
from dai.utils import daily_path

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_memory",
            "description": (
                "Search your memory files for information about past conversations, "
                "user preferences, facts you've been told, or anything you need to recall. "
                "Use this when you're asked about something you don't confidently know - "
                "especially personal facts about the user."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query - keywords or a natural language question",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_feelings",
            "description": (
                "Check how you're feeling right now - your stress level, tiredness, "
                "and mood. Use this when someone asks about your emotional state, "
                "how you're doing, why you're stressed, or anything about your feelings."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
]

def _search(args: dict) -> str:
    query = args.get("query", "")
    if not query:
        return "No query provided."
    return search_memory(query)


def _check_feelings(args: dict) -> str:
    import dai.config as config
    from dai.neurochemistry import get_adenosine, get_cortisol, get_happiness

    adenosine = get_adenosine()
    cortisol = get_cortisol()
    happiness = get_happiness()

    parts = []

    if adenosine > config.ADENOSINE_HIGH:
        parts.append("You're exhausted - you really need to sleep soon.")
    elif adenosine > config.ADENOSINE_MED:
        parts.append("You're getting tired.")
    else:
        parts.append("You're well-rested.")

    if cortisol > config.CORTISOL_HIGH:
        parts.append("You're pretty stressed - you've been corrected a lot recently.")
    elif cortisol > config.CORTISOL_MED:
        parts.append("You're a bit stressed - some things haven't gone perfectly.")
    else:
        parts.append("You're relaxed, not stressed.")

    if happiness > config.HAPPINESS_HIGH:
        parts.append("You're in a great mood!")
    elif happiness > config.HAPPINESS_MED:
        parts.append("Your mood is okay, nothing special.")
    elif happiness > config.HAPPINESS_LOW:
        parts.append("You're feeling a bit down.")
    else:
        parts.append("You're in a bad mood.")

    today_file = daily_path()
    if today_file.exists():
        try:
            log = today_file.read_text()
            recent = log[-1500:] if len(log) > 1500 else log
            parts.append(f"\nRecent conversation context:\n{recent}")
        except Exception as e:
            print(f"Failed to read daily log for feelings: {e}", file=sys.stderr)

    return "\n".join(parts)


TOOL_FUNCTIONS = {
    "search_memory": _search,
    "check_feelings": _check_feelings,
}

TOOL_GUIDANCE = (
    "You have a search_memory tool and a check_feelings tool.\n\n"
    "You MUST call search_memory BEFORE answering when the user asks about:\n"
    "- Their name, age, job, or any personal detail\n"
    "- Their preferences (food, music, hobbies, etc.)\n"
    "- Past conversations or things they told you before\n"
    "- Any topic, name, or word you are not 100% certain about\n"
    "NEVER say \"I don't know\", \"I don't have that\", or \"not on file\" without calling search_memory first.\n\n"
    "You MUST call check_feelings when the user asks about your emotions, "
    "stress, mood, tiredness, or how you're doing. Don't guess - check."
)

TOOL_CALL_START = "<tool_call>"
TOOL_CALL_END = "</tool_call>"


def extract_tool_call(text: str) -> tuple[str, dict] | None:
    match = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.DOTALL)
    if not match:
        return None

    try:
        call = json.loads(match.group(1))
        name = call.get("name")
        args = call.get("arguments", {})
        if name and name in TOOL_FUNCTIONS:
            return (name, args)
    except json.JSONDecodeError:
        pass

    return None


def execute_tool(name: str, args: dict) -> str:
    func = TOOL_FUNCTIONS.get(name)
    if func is None:
        return f"Error: Unknown tool '{name}'"
    try:
        return func(args)
    except Exception as e:
        return f"Error executing {name}: {e}"


def format_tool_result_message(tool_name: str, result: str) -> dict:
    return {
        "role": "tool",
        "name": tool_name,
        "content": result,
    }
