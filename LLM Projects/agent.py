"""
Beginner Project #1: A simple AI agent using the OpenAI API.

The agent can chat AND decide on its own to call tools:
  - get_current_time: tells the current date/time
  - calculate: does math safely

Setup:
  pip install openai
  export OPENAI_API_KEY="your-key-here"      (Windows: set OPENAI_API_KEY=your-key-here)
Run:
  python agent.py
"""

import ast
import json
import operator
from datetime import datetime

from openai import OpenAI

client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key="YOUR_API_KEY_HERE")
MODEL = "openai/gpt-oss-20b"


# ---------- 1. Tools: plain Python functions the agent can use ----------

def get_current_time() -> str:
    return datetime.now().strftime("%A, %d %B %Y, %I:%M %p")


_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("Unsupported expression")


def calculate(expression: str) -> str:
    try:
        return str(_eval(ast.parse(expression, mode="eval").body))
    except Exception as e:
        return f"Error: {e}"


# Map tool names to the actual functions
TOOL_FUNCTIONS = {
    "get_current_time": get_current_time,
    "calculate": calculate,
}

# ---------- 2. Tool descriptions: this is what the model "sees" ----------

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Get the current local date and time.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a math expression like '12 * (3 + 4)'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The math expression to evaluate",
                    }
                },
                "required": ["expression"],
            },
        },
    },
]

# ---------- 3. The agent loop ----------

messages = [
    {
        "role": "system",
        "content": "You are a helpful assistant. Use tools when they help. "
        "Keep answers short and clear.",
    }
]


def run_agent(user_input: str) -> str:
    messages.append({"role": "user", "content": user_input})

    while True:  # keep looping until the model gives a final answer
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
        )
        msg = response.choices[0].message
        messages.append(msg)

        # No tool requested -> this is the final answer
        if not msg.tool_calls:
            return msg.content

        # Otherwise run each requested tool and feed results back
        for call in msg.tool_calls:
            name = call.function.name
            args = json.loads(call.function.arguments or "{}")
            print(f"  [tool] {name}({args})")
            result = TOOL_FUNCTIONS[name](**args)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": result,
                }
            )


if __name__ == "__main__":
    print("AI Agent ready. Type 'quit' to exit.\n")
    while True:
        user = input("You: ").strip()
        if user.lower() in {"quit", "exit"}:
            break
        print("Agent:", run_agent(user), "\n")