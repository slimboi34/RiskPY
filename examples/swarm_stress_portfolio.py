"""
RiskPY Example: stress-test a portfolio with a swarm
====================================================
Three agents, one per line of business, each stress the line's annual loss; a reducer
combines them into a diversified capital figure with `capital_aggregate`. One shared
budget caps the whole swarm, and every worker's calls are in one audit ledger.

Run it:
    export ANTHROPIC_API_KEY=...
    python swarm_stress_portfolio.py
    python swarm_stress_portfolio.py --offline     # scripted models, no key, no network
"""
import json
import sys

import riskpy
from riskpy import audit
from riskpy.agents import Budget, ScriptedProvider

LINES = {
    "property": {"expected_frequency": 4, "severity_mean": 1.5e6, "severity_sd": 3e6},
    "motor": {"expected_frequency": 900, "severity_mean": 12_000, "severity_sd": 20_000},
    "liability": {"expected_frequency": 20, "severity_mean": 250_000, "severity_sd": 600_000},
}

JOB = ("Stress-test this insurance portfolio. For your line, simulate the annual loss (100,000 trials, seed 11) "
       "and report the 99.5% VaR as 'var_995' and the mean as 'mean'. The reducer combines the lines' "
       "standalone capital (VaR minus mean) with correlation 0.25 between every pair, using capital_aggregate.")

TASKS = {name: f"Line '{name}': " + ", ".join(f"{k} = {v:g}" for k, v in params.items()) for name, params in LINES.items()}

WORKER_ANSWER = {"type": "object", "properties": {"var_995": {"type": "number"}, "mean": {"type": "number"}},
                 "required": ["var_995", "mean"]}
PORTFOLIO_ANSWER = {"type": "object", "properties": {"diversified_capital": {"type": "number", "minimum": 0},
                                                     "diversification_benefit": {"type": "number"}},
                    "required": ["diversified_capital", "diversification_benefit"]}


def scripted():
    script, capital = {}, []
    for name, params in LINES.items():
        args = {**params, "trials": 100_000, "seed": 11}
        out = riskpy.tools.call("aggregate_loss", args)
        capital.append(out["var"]["0.995"] - out["mean"])
        script[name] = [{"tool_calls": [{"name": "aggregate_loss", "arguments": args}]},
                        {"tool_calls": [{"name": "submit_result",
                                         "arguments": {"var_995": out["var"]["0.995"], "mean": out["mean"]}}]}]
    corr = [[1.0 if i == j else 0.25 for j in range(3)] for i in range(3)]
    agg = riskpy.tools.call("capital_aggregate", {"standalone": capital, "correlation": corr, "names": list(LINES)})
    script["reducer"] = [
        {"tool_calls": [{"name": "capital_aggregate",
                         "arguments": {"standalone": capital, "correlation": corr, "names": list(LINES)}}]},
        {"tool_calls": [{"name": "submit_result", "arguments": {
            "diversified_capital": agg["total"], "diversification_benefit": agg["diversification_benefit"]}}]},
    ]
    return ScriptedProvider(script, model="scripted")


def main(argv):
    provider = scripted() if "--offline" in argv else "anthropic"
    result = riskpy.swarm(JOB, shape="fan_out", tasks=TASKS, tools=["aggregate_loss", "capital_aggregate"],
                          provider=provider, output_schema=WORKER_ANSWER, reducer_schema=PORTFOLIO_ANSWER,
                          budget=Budget(max_turns=24, max_tool_calls=30, max_tokens=600_000, max_seconds=600))
    for w in result.workers:
        print(f"{w.name:<10} {w.stop:<10} {json.dumps(w.output)}  ({w.provider['model']}, {len(w.tool_calls)} calls)")
    print("diversified capital:", json.dumps(result.output) if result.ok else result.error)
    print("budget used:", json.dumps({k: result.budget[k] for k in ("turns", "tool_calls", "input_tokens",
                                                                     "output_tokens")}))
    print("ledger head:", result.ledger_head)
    print(audit.replay(result.ledger).summary().splitlines()[1])
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
