"""
RiskPY Example: price an excess-of-loss layer with Claude
=========================================================
One agent, two tools, a schema for the answer, and an audit ledger that pins the run.

The agent may call only `layer_loss` (closed form) and `aggregate_loss` (simulation);
anything else it asks for is refused and recorded. Every model reply and every tool call
goes to the ledger, so the numbers can be verified and replayed afterwards.

Run it:
    export ANTHROPIC_API_KEY=...          # your own key; nothing else to install
    python agent_price_layer.py
    python agent_price_layer.py --offline # no key, no network: a scripted model plays Claude
"""
import json
import sys

import riskpy
from riskpy import audit
from riskpy.agents import ScriptedProvider

TASK = """A property book has about 3 large losses a year; claim sizes have mean 2m and
standard deviation 4m. Price the per-risk layer 5m xs 5m: the expected annual loss to the
layer, its rate on line, and how many claims a year reach it. Also give the book's 1-in-200
ground-up annual loss (seed 7, 100,000 trials)."""

ANSWER = {
    "type": "object",
    "properties": {
        "expected_layer_loss": {"type": "number", "minimum": 0},
        "rate_on_line": {"type": "number", "minimum": 0},
        "claims_into_layer": {"type": "number", "minimum": 0},
        "ground_up_var_995": {"type": "number", "minimum": 0},
        "comment": {"type": "string", "maxLength": 1000},
    },
    "required": ["expected_layer_loss", "rate_on_line", "claims_into_layer", "ground_up_var_995"],
}

BOOK = {"expected_frequency": 3, "severity_mean": 2e6, "severity_sd": 4e6}


def scripted():
    """What a model would do: call both tools, then hand in the numbers they returned."""
    layer = riskpy.tools.call("layer_loss", {**BOOK, "attachment": 5e6, "limit": 5e6})
    book = riskpy.tools.call("aggregate_loss", {**BOOK, "trials": 100_000, "seed": 7})
    return ScriptedProvider([
        {"text": "I'll price the layer in closed form and simulate the book.",
         "tool_calls": [{"name": "layer_loss", "arguments": {**BOOK, "attachment": 5e6, "limit": 5e6}},
                        {"name": "aggregate_loss", "arguments": {**BOOK, "trials": 100_000, "seed": 7}}]},
        {"tool_calls": [{"name": "submit_result", "arguments": {
            "expected_layer_loss": layer["expected_layer_loss"], "rate_on_line": layer["rate_on_line"],
            "claims_into_layer": layer["claims_into_layer"], "ground_up_var_995": book["var"]["0.995"],
            "comment": "Pure premium, no loadings."}}]},
    ], model="scripted-claude")


def main(argv):
    provider = scripted() if "--offline" in argv else "anthropic"   # claude-opus-5-5 by default
    result = riskpy.agent(TASK, tools=["layer_loss", "aggregate_loss"], provider=provider, output_schema=ANSWER,
                          max_turns=6, max_tool_calls=6, max_seconds=180)
    print(json.dumps(result.output, indent=2) if result.ok else f"stopped: {result.stop} {result.error}")
    print(f"turns {result.turns}, tool calls {len(result.tool_calls)}, tokens "
          f"{result.input_tokens + result.output_tokens}, ledger head {result.ledger_head}")
    replayed = audit.replay(result.ledger)
    print(replayed.summary().splitlines()[1])
    return 0 if result.ok and replayed.ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
