# RiskPY v0.10.1 — Release Notes

**Release date:** 2026-12-28  
**Type:** Patch release — batch pricing of CSV files saved by Excel  
**Install:** `pip install -U open-riskpy`

## Fixed

- **`UnderwritingApp.calculate_batch` could price a book without its first column.** Excel's
  "CSV UTF-8" format starts the file with a byte-order mark, which stayed on the first column's
  name: that input was then missing from every row, and the premiums were wrong with no error
  (a book rated on its first column alone came out at 0). The mark is now removed. **If you
  priced a batch from a "CSV UTF-8" file with an earlier version, price it again.**
- A CSV saved by Excel as plain "CSV" (Windows-1252) with accented names is now read on every
  system. It raised `UnicodeDecodeError` on macOS and Linux, and a UTF-8 file's accented text
  was exported garbled on Windows.

No calculator, simulation or agent behaviour changes.

---

# RiskPY v0.10.0 — Release Notes

**Release date:** 2026-12-18  
**Type:** Minor release — secure agents and swarms over your own AI API, a `layer_loss` tool, and a security refresh. New API, new refusals and new error codes; no calculator results change except the Clayton sampler at θ below about 1e-12, which was wrong  
**Install:** `pip install -U open-riskpy`

---

## TL;DR

- **Agents on your own key.** `riskpy.agent(task, tools=[...], provider="anthropic")` runs a
  tool-using agent over RiskPY's calculators on Claude (`ANTHROPIC_API_KEY`; `claude-opus-5-5`
  by default, `claude-sonnet-5-5` and `claude-haiku-5-5` by name), any OpenAI-compatible Chat
  Completions API (`OPENAI_API_KEY`, `OPENAI_BASE_URL`), a local Ollama model or OpenRouter.
  Least privilege (an explicit tool allowlist is required), hard caps on turns, tool calls,
  tokens and wall-clock seconds, schema-checked structured output, tool results treated as
  untrusted data, and every model reply and tool call recorded in the audit ledger.
- **Swarms.** `riskpy.swarm(job, shape=...)` runs several agents on one job under one shared
  budget: `fan_out` (a worker per line of business or scenario, then a reducer), `vote`
  (independent analysts, combined by a median/majority consensus with agreement statistics) and
  `review` (an analyst and a reviewer who critiques until it approves). Every worker's provider,
  model, tool calls and output are kept.
- **Bring your own client.** `riskpy.tool_schemas(format="anthropic" | "openai" | "mcp")` gives
  your client the tool definitions; `riskpy.execute_tool_call(call, tools=[...])` validates and
  runs a model's tool call through the same checks, limits and ledger and returns a result that
  is safe to send back (`.to_anthropic()`, `.to_openai()`, `.to_mcp()`).
- **Still zero dependencies.** The HTTP is `urllib`; `ScriptedProvider` runs everything offline,
  and can re-drive a recorded run from its ledger.
- **`layer_loss`**, a new calculator: expected annual loss to a per-claim excess-of-loss layer
  in closed form (34 calculators).
- **Security refresh.** `cargo audit` and `pip-audit` clean; Dependabot updates folded in
  (pyo3 0.30.1, zip 9.10.0, four Actions); an adversarial review of the agent surface found
  9 defects in 0.9.0 (none high) and the review of the new agents module found more; all fixed
  with regression tests. See Security.

---

## New

### `riskpy.agents` — agents and swarms over your own AI API

Docs: [Agents over your own AI API](https://slimboi34.github.io/RiskPY/agents-api/).
Every function below is also at the top level (`riskpy.agent`, `riskpy.swarm`,
`riskpy.tool_schemas`, `riskpy.execute_tool_call`), imported lazily.

- `tool_schemas(format="anthropic", tools=None) -> list[dict]` — tool definitions in the
  Anthropic (`input_schema`), OpenAI (`{"type": "function", ...}`) or MCP (`inputSchema`) shape.
  `tools` is an allowlist of names, `"calculators"`, or None for every runnable calculator.
- `execute_tool_call(call, *, tools=None, result_chars=None, via="agent") -> ToolResult` —
  accepts an Anthropic `tool_use` block, an OpenAI `tool_calls` item, an MCP call or a
  `(name, arguments)` pair; never raises for model input. `ToolResult(id, name, ok, content,
  result, error)` with `to_anthropic()`, `to_openai()`, `to_mcp()`, `to_dict()`.
- `agent(task, *, tools, provider=None, system=None, output_schema=None, budget=None,
  max_turns=None, max_tool_calls=None, max_tokens=None, max_seconds=None,
  max_output_tokens=None, audit=None, note=None, name="agent", result_chars=None,
  max_output_attempts=3) -> AgentResult` — the tool loop. `AgentResult(name, role, ok, output,
  text, stop, error, turns, tool_calls, input_tokens, output_tokens, seconds, provider,
  ledger_head, transcript, ledger)`; `stop` is `completed`, `budget`, `refused`, `max_tokens`,
  `invalid_output` or `error`.
- `swarm(job, *, shape="fan_out", tools, provider=None, tasks=None, workers=3,
  output_schema=None, reducer_schema=None, reduce=True, rounds=2, system=None, budget=None,
  worker_turns=8, worker_tool_calls=16, parallel=True, audit=None, note=None,
  result_chars=None) -> SwarmResult` — `SwarmResult(shape, ok, output, workers, budget,
  ledger_head, reducer, reviews, consensus, error, ledger)`.
- `Budget(max_turns=12, max_tool_calls=40, max_tokens=400_000, max_seconds=300.0,
  max_output_tokens=8_192)` — thread-safe caps, shareable across agents.
- Providers: `AnthropicProvider(api_key=None, model=None, base_url=None, timeout=120.0,
  max_retries=2)`, `OpenAIProvider(api_key=None, model=None, base_url=None, timeout=120.0,
  max_retries=2, name=None)` with `.ollama(model)` and `.openrouter(model)`,
  `ScriptedProvider(script, model="scripted")` with `.from_ledger(source, agent=None)`,
  `provider(spec=None, **kwargs)` ("anthropic", "anthropic:MODEL", "openai:MODEL",
  "ollama:MODEL", "openrouter:MODEL", or from the environment), `configured_providers()`,
  and the `Provider` base class (`complete(ModelRequest) -> ModelResponse`) for your own.
- `consensus(outputs) -> {"value", "agreement", "n"}`, `validate_output(value, schema) ->
  list[str]` (a JSON Schema subset), `CLAUDE_MODELS`, `DEFAULT_CLAUDE_MODEL`, `AGENT_LIMITS`.
- Errors: **RP409** (tool not on the allowlist) and a new family **RP6xx** — RP601 provider not
  configured, RP602 insecure endpoint, RP603 request failed, RP604 reply unusable, RP605 budget
  used up, RP606 output does not match the schema, RP607 model declined, RP608 invalid agent
  configuration.
- Examples: `examples/agent_price_layer.py` (price an XoL layer with Claude) and
  `examples/swarm_stress_portfolio.py` (stress-test a portfolio with a fan-out swarm); both run
  offline with `--offline`.

### `layer_loss` tool

`layer_loss(expected_frequency, severity_mean, severity_sd, attachment, limit)`: Poisson claim
counts, lognormal claim sizes from their money-scale mean and sd, per-claim layer
`limit xs attachment`. Returns `expected_layer_loss`, `rate_on_line`, `claims_into_layer`,
`claims_exhausting_layer`, `mean_loss_per_claim_into_layer`, `share_of_ground_up_loss` and the
lognormal `severity_mu` / `severity_sigma`. Closed form, from the survival side so high layers
keep their digits; checked against 40-digit mpmath quadrature (relative error ≤ 3e-14).

### Diagnostics and context

- `riskpy-doctor` has an `agents` check: the module loads, which providers the environment
  configures (keys reported as set, never shown), and a warning for an `ANTHROPIC_BASE_URL` /
  `OPENAI_BASE_URL` that is not HTTPS or loopback.
- `riskpy-context` has an "Agents over your own AI API" section and lists `riskpy.agents`.
- `audit.ReplayReport.events`: `agent:*` ledger entries are counted as events, not skipped.
- `publish.yml` checks that the sdist and wheels contain only `riskpy/` and the Rust crates.

---

## Security

There were two adversarial reviews, each confirming findings with a running repro (exit 1 while
present). One covered the 0.9.0 agent surface (tools, MCP server, audit ledger, context,
diagnostics). The other covered the new `riskpy.agents`. Nothing found was memory-unsafe, gave
an agent access to files, or let an edited ledger entry pass `verify_chain`. Every finding is
fixed and has a regression test (`tests/test_security_0100.py`, `tests/test_agents_api.py`).

**The 0.9.0 agent surface (9 findings: 5 medium, 4 low)**

- *medium* — The Clayton copula sampler drew u = 1 for every draw at θ below about 1e-16
  (`1 + E/V` rounded to 1). The result was silently wrong: `capital_allocation(copula="clayton",
  copula_theta=1e-20)` gave a total mean of 1,972 where 3 is right. It now samples
  `exp(−log1p(E/V)/θ)`.
- *medium* — Replay rebuilt a `$riskpy` ndarray tag with whatever dtype it named, so a 433-byte
  hostile ledger line allocated 400 MB in `riskpy-audit replay`, `report --check` or
  `riskpy_audit check=true`. Replay now refuses arrays over 64 MB, items over 64 KB, and shapes
  that disagree with the data.
- *medium* — A ledger path that was not a regular file was a problem. `RISKPY_AUDIT_FILE` or an
  `riskpy-audit` path pointing at a FIFO hung every tool call (or the command) forever; pointing
  at `/dev/zero` read without end. Ledgers are now opened non-blocking and must be regular files
  (RP505). `riskpy-mcp --audit` checks this at startup.
- *medium* — `scenario_table` replies were unbounded: a 10 KB request could ask for a 24 MB reply,
  a 62 MB MCP response and a 24 MB ledger entry. A reply over `LIMITS["result_numbers"]`
  (250,000 numbers) is now refused (RP405) after the base run and before the scenarios run.
- *medium* — `riskpy-mcp` ran as many concurrent tool calls as the SDK's 40 worker threads.
  Six calls at the documented limit took the server to 1.5 GB. At most `RISKPY_MCP_CONCURRENCY`
  (default 2) now run at once. The slot is held inside the worker thread, so an abandoned
  (cancelled) call keeps it until it really finishes.
- *low/medium* — `audit.status()` (the `riskpy_audit` tool and `riskpy://audit`) parsed and
  re-hashed the whole ledger on every call. It now streams and verifies incrementally (see
  Changed).
- *low* — With `RISKPY_TRACE_FILE` pointing at a FIFO, every call hung. `riskpy-tools trace` on
  `/dev/zero` read without end. The trace file must now be a regular file, and the reader keeps
  only the last N entries.
- *low* — `riskpy-mcp` never answered a request whose arguments held an integer of 4,300 or more
  digits (both parsers refused it). It now replies with -32700.
- *low* — `sensitivity` with `relative=true` and a bump that overflows (`1e308`) gave RP304
  without naming a parameter. It is now RP405 on `bump`.

**The new `riskpy.agents` (10 findings before release: 5 medium, 5 low)**

- *medium* — An allowed meta-tool (`sensitivity`, `scenario_table`) could drive a calculator
  that was not on the allowlist. It may now drive only allowed tools (RP409).
- *medium* — The token budget was checked only against usage already reported. One turn
  carrying many large tool results could send a 149,000-token request under a 20,000-token cap,
  and swarm workers in flight were not counted. Each request's size is now estimated and
  charged before it is sent, and reserved across a swarm.
- *medium* — A reply that dripped in a byte at a time held an agent far past `max_seconds`
  (31 s for a 3 s cap): the socket timeout bounds one read, not the reply. Replies are now read
  in chunks against the run's deadline.
- *medium* — An `http_proxy` in the environment received loopback requests, and with them the
  key, in clear. Loopback requests now use no proxy.
- *medium* — `consensus()` (the vote swarm) was quadratic in the number of keys: 8 answers of
  20,000 keys took 39 s. It is now linear and capped at 200 keys, and an oversized
  `submit_result` answer is refused.
- *low* — A worker's output could close its untrusted-data block early (`</worker_outputs>`).
  `<` and `>` are now escaped inside data blocks.
- *low* — NaN and Infinity in a provider's JSON were accepted, then broke `AgentResult.to_dict()`
  and the next request. They are now refused (RP604 from a provider, RP406 in tool arguments).
- *low* — `ScriptedProvider.from_ledger` raised bare errors on malformed entries and replayed
  forged ones. It now verifies the hash chain (`verify=True`) and type-checks entries (RP604).
- *low* — The API key was visible in tracebacks formatted with local variables (Sentry, rich,
  `pytest -l`). Request headers now hide their values in `repr`.
- *low* — Any `*.localhost` name counted as loopback, though many resolvers send such names
  to DNS. Only `localhost` and loopback IPs count now, and a malformed URL is RP602 rather than
  a bare `ValueError`. Token counts a provider reports as negative, non-numeric or absurd now
  count as 0.

**Dependencies.**
- `cargo audit`: no advisories in the Rust core's 45 crates.
- `pip-audit`: no known vulnerabilities in the dev, test, MCP and docs dependencies.
- Folded in Dependabot #15 (pyo3 0.29.3 → 0.30.1, zip 9.8.1 → 9.10.0) and #13 (setup-python 7.1.0,
  rust-cache 2.9.3, gh-action-pypi-publish 1.14.3). The older Actions PRs #1, #3, #4 and #6 were
  already superseded.
- pyo3 0.30 makes `skip_from_py_object` the default, so the explicit option on `Field` is gone.

---

## Changed

- `audit.status()` and the `riskpy_audit` tool verify **incrementally**. They remember the
  verified prefix (file identity, byte offset, entries, head), confirm the last verified line is
  still in place, and check only lines appended since; a truncated or rewritten tail is verified
  again from the start. A change to an older line that leaves the remembered tail in place is
  caught by `verify_chain` and `riskpy-audit verify`, which always read everything.
  `status(check=True)` reads only the last `replay_last` lines for its replay.
- New refusals: `scenario_table` replies over 250,000 numbers (RP405); an overflowing relative
  `sensitivity` bump (RP405 on `bump`); ledger and trace paths that are not regular files (RP505).
- `LIMITS` gains `result_numbers` (250,000).
- `riskpy-mcp` runs at most `RISKPY_MCP_CONCURRENCY` (default 2, at most 16) tool calls at once;
  further calls wait.
- `ReplayReport` gains `events`. `agent:*` entries are counted there, not under `skipped`.
- Clayton copula samples at very small θ change (they were wrong). Other seeded results do not
  change.

---

## Verified

- 2,289 tests against the installed wheel (2,115 at 0.9.0). CI: Ubuntu 3.10–3.13, macOS and
  Windows 3.10 and 3.13, Rust on all three.
- `riskpy-verify --no-oracle` passes 125/125. `cargo test -p riskpy-core` and
  `cargo clippy --all-targets -- -D warnings` are clean. `mkdocs build --strict` is clean.
- Both examples run offline (tested). The HTTP providers are tested against a fake
  Anthropic/OpenAI server on 127.0.0.1: wire format, headers, retries, redirects, timeouts,
  oversized and malformed replies, and key redaction.
- `layer_loss` matches 40-digit mpmath quadrature on four layers to ≤ 3e-14 relative.

---

## Known limits

- `riskpy.agents` was tested against wire-format fakes, not a live Anthropic or OpenAI endpoint,
  for this release.
- A model can still follow instructions it reads in tool results. RiskPY marks them as data and
  escapes them, but cannot make a model obey.
- Token caps use the provider's reported usage plus an estimate of each request (characters / 4).
  A provider that reports no usage is capped by turns, tool calls and seconds.
- `max_seconds` is checked between steps and bounds each HTTP request. A single tool call
  already running is not interrupted.
- Redaction catches keys RiskPY was given and common key shapes. A secret of another shape typed
  into a task is recorded as typed.
- `validate_output` implements a JSON Schema subset (see the docs). Other keywords are ignored.
- `audit.status()` checks new lines and the remembered tail only. Use `riskpy-audit verify` for
  the whole file.

---

## Upgrading

`pip install -U open-riskpy`. Nothing that worked in 0.9.0 needs changing, unless:
- an agent drove `scenario_table` with replies over 250,000 numbers (split them over several calls);
- `RISKPY_AUDIT_FILE` or `RISKPY_TRACE_FILE` pointed at something other than a regular file.

To use the agents, set `ANTHROPIC_API_KEY` (or `OPENAI_API_KEY` with `RISKPY_OPENAI_MODEL`, or run
Ollama) and call `riskpy.agent(..., tools=[...])`.

---

# RiskPY v0.9.0 — Release Notes

**Release date:** 2026-11-22  
**Type:** Minor release — the compiled core is rewritten in Rust, and the 21 defects that machine-driven testing found in 0.8.0 are fixed or documented. Seeded Monte Carlo results change, and some inputs are now refused; see Changed  
**Install:** `pip install -U open-riskpy`

---

## TL;DR

The compiled core, about 1,400 lines of C++ bound with pybind11, is now Rust, bound with
PyO3 and built by maturin. It is still the extension module `riskpy.cpp_underwriter`, with
the same classes, methods, argument names, defaults, conversions and exceptions, so
`import riskpy` and everything built on it work unchanged.

- **Same answers.** A differential test sent 76,116 generated calls to the 0.8.0 C++ core
  and to the Rust core. None differed beyond the changes listed below. Pure arithmetic is
  bit-identical; results that go through pow, erfc, sin or cos differ by at most 4.9e-15
  relative.
- **New random numbers, the same on every platform.** The C++ core drew from the standard
  library's distributions, which libc++, libstdc++ and MSVC implement differently, so a
  seed gave different numbers on macOS, Linux and Windows. That is the CI failure of
  2026-11-21. The Rust core draws from a PCG64-DXSM stream with its own samplers and
  pure-Rust maths, so a seed gives the same numbers everywhere. **Seeded
  `MonteCarloSimulator` results differ from 0.8.0.** All 32 sampler checks and all 14
  simulation checks against closed forms and against 0.8.0 pass.
- **The two deferred core fixes.** `present_value` and `future_value` keep their digits
  for tiny rates: the worst `present_value` error for rates of ±1e-16 to ±1e-5 drops
  from 100% to 3.7e-16 (4,000 random calls against a 50-digit evaluation).
  They also refuse negative periods and NaN or infinite payments with `ValueError`.
- **One wheel per platform.** The extension uses the stable ABI (abi3, CPython 3.10+), so
  one wheel per platform serves every Python version. Building from source needs a Rust
  toolchain instead of a C++ compiler, CMake, pybind11 and OpenXLSX.
- **Speed.** Six of the eight measured workloads are faster, from 1.15× to 2.56×; two are
  slower, at 0.82× and 0.87×. See Speed.
- **Machine-driven testing of 0.8.0.** About 270,000 schema-driven tool calls, in process and
  over MCP stdio, with coverage-guided fuzzing; 890,198 byte and line tamper edits of audit
  ledgers; numerics against 40–50-digit mpmath oracles and closed forms; and 2,207 mutants on
  the 2,790 lines 0.8.0 changed. It confirmed 21 defects: none critical or high, 5 medium, 16
  low. All 21 are fixed here, except one documented as a limit (a ledger whose numbers another
  JSON tool re-spells). Every repro script exits 0 against this build but that one. The
  campaign's 162 property tests and 192 mutation-killing tests are in the suite. See Security
  and Fixed.

Measurements, scripts and tables: `benchmarks/rust_core/` (RESULTS.md).

---

## Security

From the machine testing of 0.8.0. Nothing found was memory-unsafe, gave an agent access to
files, or let an edited ledger entry pass `verify_chain(expected_head=...)`.

- **One agent call could disable the audit check.** A `scenario_table` scenario that
  overrides an argument with an integer beyond float range (one JSON number, `10**400`) is
  refused, and its overrides are echoed in the successful result. The ledger stored the
  integer exactly and verified, but `audit.replay`, `report(check=True)`, `status(check=True)`
  and `riskpy_audit(check=true)` then failed on it with OverflowError (RP304 or RP900) for
  every later check of that ledger. Replay now compares integers exactly, and any entry that
  cannot be replayed is skipped with the reason instead of stopping the replay.
- **`audit.record()` in two threads mixed up the evidence.** The active ledger was one
  process-wide value that each block saved and restored. With two threads each in their own
  block, a call landed in the other thread's ledger or in none, and a ledger stayed active
  after its block and recorded calls made outside every block. Each thread (and asyncio task)
  now has its own innermost block; see Changed.
- **Meta-tools ran unrepeatable simulations.** `scenario_table` checked the seed only in the
  base arguments, so a scenario `{"seed": 0}` drew fresh numbers; `sensitivity` accepted
  `parameter="seed"`, whose down run was seed 0. The numbers were sampling noise, and replay
  reported drift on a ledger nobody had touched. Both are refused now (RP113 and RP108), and
  replay skips such calls in ledgers written by 0.8.
- **`capital_allocation` at its own limit took about 10 s and 0.6–0.8 GB per call**, and
  `riskpy-mcp` runs calls concurrently. `LIMITS["capital_cells"]` drops from 2 × 10⁷ to
  5 × 10⁶: about 2 s and at most 250 MB at the new limit (20 lines × 250,000 trials with the
  Gaussian, t and Gumbel copulas, measured on the same Apple M4, its speed normalised by the
  repository's own capital benchmark). The meta-tools' work budget uses the same limit.

## Fixed

- **Windows: concurrent ledger writers no longer overwrite each other's lines.** The C runtime's
  `O_APPEND` on Windows is a seek to the end followed by a write, so two processes appending at
  once could land on the same offset (CI saw 8 to 13 of 60 entries lost). Each append now holds a
  byte-range lock on Windows while it reads the tail and writes its line. POSIX appends were
  already atomic. The one-writer-at-a-time advice stands.

### Agent tools and MCP

- **An overflowed number is RP304, never `null`.** `option_greeks`, `basel_irb_capital` and
  `merton` built their JSON themselves, so `call()`'s finite check saw `null` where a number
  had overflowed, and the call succeeded with missing fields (`black_scholes` with the same
  inputs said RP304). Every tool that builds its own JSON now runs the check first, and the
  check looks inside dataclasses and NumPy values. `merton` names `assets` when its leverage
  overflows.
- **A `null` that is null by construction says why.** `merton`'s `distance_to_default` is
  ±infinite when σ√T is zero: it is `null`, with `"deterministic": true` and a `note`.
  `mack_chain_ladder` refused a fully developed triangle (reserve 0) with a false RP304,
  because `total_cv` = `total_se / total_reserve` is NaN there by design; it now answers with
  `total_cv` `null` and a `note`. `chain_ladder` already answered.
- **`black_scholes(explain=true)` never refuses a price `explain=false` gives.** For a tiny
  σ√T, d1 is legitimately −inf, and the whole answer was refused with RP304. Diagnostics that
  are not finite are now `null`, named in `explain.degenerate`.
- **Coded errors with the parameter named**, for the four that were bare:
  - `black_scholes`, `option_greeks` and `merton` with a σ√T that underflows to 0 (σ = 5e-324,
    T = 1e-4) divided by zero. They now price the discounted intrinsic value, as at σ = 0.
  - `aggregate_loss` with `severity_sd` so small that the lognormal σ is 0 got the core's bare
    "Severity sigma must be strictly positive" (RP100, no parameter); the Rust core raises the
    same as the C++ did. The tool now refuses it first: RP102, `severity_sd`. Any other
    refusal from the core is mapped to the argument it concerns.
  - `sensitivity` with a base value too large for a float: RP405 naming the parameter, not
    RP304 "int too large to convert to float".
  - `short_rate_zero_bond` with CIR and a tiny `kappa` and `sigma` (1e-170) divided by zero. It
    now prices the limit, e^(−rτ).
- **`riskpy-tools trace`** no longer dies with a RecursionError traceback on a trace-file line
  nested 100,000 deep; the line is skipped, as documented.
- **`riskpy-mcp` answers a request its SDK's parser drops.** The MCP SDK's stdio transport
  (2.3.0) refuses a lone surrogate escape (`"\ud800"`) or nesting deeper than about 200, which
  Python's parser and most clients accept, and drops the line without a reply, so the client
  waited forever. The server now recovers the request id from the parse error and answers
  `-32700 Parse error` (or `-32600 Invalid Request` for valid JSON that is not JSON-RPC), and
  carries on.

### Numerics

- **`Model.stress`: a formula that changes an input in place corrupted every scenario.**
  `claims -= deductible` applied the deductible twice in each scenario, because every scenario
  was built from the arrays the base run's formula had changed, and the base's `inputs` held
  the formula's scratch values. The formula now gets the draws read-only and, if it writes
  into one, is run again on copies. `Model.run` and `simulate` protect the draws the same way.
  Formulas that do not write into their inputs cost nothing extra.
- **`joint_exceedance` keeps its digits for every copula** (`copula_dependence` too). It was
  1 − 2q + C(q, q) for all but the plain Gumbel, which cancels: at q = 1 − 1e-9 a near-
  independent copula gave 0, a Frank copula with θ = 1e-6 was "2.22× independent" at
  q = 1 − 1e-8, and `GaussianCopula(−0.7)` gave 5.55e-16 for 3.0e-17 at 0.999. It is now
  C(1 − q, 1 − q) for the Gaussian, t, Frank and survival copulas and a sum of non-negative
  terms for Clayton and Gumbel. Worst error against 50-digit mpmath: 6.2e-13 Gaussian, 5.3e-14
  t, 3.3e-14 or better for the Archimedean families. The Gaussian and t CDFs integrate to a
  relative tolerance, so their corner values keep their digits too.
- **`FrankCopula` at a tiny θ.** For |θ| below about 1e-160 the CDF was 0 (or min(u, v) for
  θ < 0) instead of uv. It is now uv to rounding for a tiny θ, at any non-zero θ down to
  5e-324, and a negative θ keeps relative precision in the corner. So do the survival Clayton
  and Gumbel CDFs.
- **`GaussianCopula.cdf`** stays within both Fréchet bounds and is monotone. At strong
  negative correlation it fell up to 3e-14 below u + v − 1 and was not monotone along a row.
- **`Bond.yield_to_maturity`** raised a bare OverflowError for annual bonds longer than 154
  years (520 semi-annual): the price at its −99% lower bracket overflowed. That price now
  counts as infinite, and a price beyond double precision is RP304 naming `ytm`.
- **`norm_ppf` is machine precision near p = 0.5, as documented.** It was 1.1e-9 relative for
  |p − 0.5| below 1e-7, though never more than 1.3e-16 absolute. The central band
  ¼ < p < ¾ now refines with a Newton step on erf: within 6e-16 relative of 40-digit mpmath
  down to |p − 0.5| = 1e-16, at the same speed.
- **CIR bond prices for a small κτ.** Found while fixing the tiny-`kappa` error above: two
  cancellations lost digits when κτ and σ were small, up to 1.1e-4 relative at κ = 1.3e-14
  and 1.3e-9 at κ = 1e-8, σ = 1e-9, τ = 10. γ is now a hypot and B and ln A are written
  without cancellation: within 2.3e-15 of 120-digit mpmath over 1,506 random cases with κ from
  1e-14 to 10, σ from 0 to 0.3 and τ from 1e-4 to 100.

### Audit ledger

- **Replay of a call refused for an over-long tool name** reported false drift: the ledger
  keeps such a name as a clipped repr, which replays as an unknown name (RP401, not RP405). It
  is skipped with the reason.
- **Replay of a `scenario_table` with a tuple or bytearray override** reported false drift:
  the refused scenario's message quotes the value's repr, and the ledger stores a tuple as a
  list. A scenario refused inside a successful `scenario_table` is now compared by its error
  code, as a refused call is, and a bytearray is echoed like bytes.
- **`verify_chain` names the position of a line without a digest**, not the `seq` the line
  claims for itself (a foreign `{"seq": 999}` at line 2 was "BROKEN at entry 999").
- **A file ledger that has recorded nothing yet** (its file is created by the first entry) is
  an empty, intact ledger for `verify_chain`, `replay` and `report`, as `ledger.head` and the
  status already said. They raised RP505. A path given as a string that does not exist is
  still RP505.

---

## Changed

### The core is Rust

- `rust/core` (`riskpy-core`) is the core in plain Rust, with no Python in it: rating,
  triangles, credibility, exposure rating, rate analysis, the FFT, the Monte Carlo
  simulator with its random stream and samplers, and the .xlsx writer.
  `rust/python` (`riskpy-python`) holds the PyO3 bindings. Its dependencies are PyO3,
  `libm`, `zip` (pure-Rust deflate) and `getrandom`.
- Every argument check, its order and its `ValueError` message is ported one for one,
  including the 0.4.1 and 0.6.0 hardening:
  - NaN refused everywhere, so the NaN-frequency infinite loop is impossible;
  - frequencies above 1e9 refused;
  - negative-binomial claims as a true gamma–Poisson mixture, with the Poisson limit for
    tiny dispersion;
  - the FFT grid sized from λ, with wrap-around detection and the 2^24 cap;
  - the exact lognormal loss elimination ratio;
  - the zero-then-positive triangle column refused.
- Arguments convert by pybind11 3's rules, so the same calls succeed and the same calls
  fail.
  - NumPy arrays, generators and sets are accepted for lists; plain iterators are not.
  - `Decimal("5.7")` is the int 5, and a float for an int is a `TypeError`.
  - Ints outside a C++ `int` are a `TypeError`, and so is a seed outside 0…2^32−1.
  - `bytes` are accepted for strings.
  - The text of a `TypeError` is new; its type is not.
- All five `simulate_*` methods release the GIL, as in 0.6.0, and now so do the four
  `FourierTransform` functions.
- The extension has a `__version__` (the crate's version, kept equal to the package's).
  `riskpy-doctor` reports it, and the publish guard checks the two match.
- A Python callback that returns something other than a number still raises
  `RuntimeError`, with new wording.
- The classes have docstrings, and `inspect.signature` works on their methods.

### Results that change

- **Seeded `MonteCarloSimulator` results, all five methods**, and with them the
  `aggregate_loss` tool's seeded output. Replaying a 0.8.0 audit ledger that holds seeded
  `aggregate_loss` calls shows drift. Seed 0 still means a fresh seed. The stream:
  - A non-zero 32-bit seed is spread over 256 bits by SplitMix64 and fed to
    PCG64-DXSM's standard seeding. The output matches NumPy's `PCG64DXSM` given the same
    state.
  - The samplers are written in the core:
    - uniform from the top 53 bits;
    - normal by Marsaglia's polar method;
    - gamma by Marsaglia–Tsang, with a cancellation-free log test for huge shapes;
    - Poisson by inversion below λ = 10 and Hörmann's PTRS above, accepting with
      Loader's saddle-point log-pmf (exact to ulps at λ = 1e9);
    - binomial by inversion and BTPE.
  - Every transcendental function comes from the pure-Rust `libm`, and Rust never fuses
    a multiply-add, so the numbers do not depend on the platform.
  - `tests/test_rust_core.py` pins seeded draws against an independent Python
    implementation of the stream, on every CI platform.
- **`ActuarialMath.present_value` / `future_value`** are computed as
  `−expm1(−n·log1p(r))/r` and `expm1(n·log1p(r))/r`. For ordinary rates they move in the
  last bits: the worst error against a 50-digit evaluation goes from 2.0e-12 to 1.0e-13.
  For tiny rates the old forms lost every digit: at r = 5e-324 the present value of 1 for
  one period was 0, and it is now 1.
- **Last-bit differences** where the C++ called the C library: `increased_limits_factor`,
  `layer_premium`, `loss_elimination_ratio`, `trend_factor`, the FFT functions and
  zero-volatility economic paths. Measured: at most 4.9e-15 relative.
- **The 0.8.0 macOS arm64 wheel fused multiply-adds.** clang contracted `a*b + c` into one
  FMA by default, so `experience_mod_factor`, `credibility_weighted_rate` and the FFT
  butterflies differed by an ulp between that wheel and the x86_64 Linux and Windows
  wheels.
  - In 20,000 random calls the arm64 wheel matched the fused value every time the two
    evaluations differed: 2,283 times for `experience_mod_factor`, 3,443 for
    `credibility_weighted_rate`.
  - 0.9.0 computes the unfused value on every platform, as the x86_64 wheels did.

### New refusals

- `ActuarialMath.present_value` / `future_value` with negative `periods` raise
  `ValueError("Periods must be non-negative")`. With a NaN or infinite `payment` they
  raise `ValueError("Payment must be finite")`. These were 0.8.0's known limit.

### From the machine testing of 0.8.0

- **New refusals.**
  - `scenario_table`: a scenario that sets `seed` to 0 (or 0.0, or null) for a simulation,
    RP113 on `scenarios`, before anything runs.
  - `sensitivity`: `parameter="seed"`, RP108 on `parameter`.
  - `capital_allocation`: more than 5 × 10⁶ trials × lines, RP405 (it was 2 × 10⁷). Six lines
    of 1,000,000 trials are now refused; five are not.
  - `aggregate_loss`: a `severity_sd` whose lognormal σ underflows is RP102 on `severity_sd`
    (it was RP100 with no parameter).
  - `merton` whose leverage overflows is RP304 on `assets`, and `option_greeks` /
    `basel_irb_capital` with an overflowed number are RP304; 0.8.0 answered `null` for them.
- **New fields.** `merton`: `"deterministic": true` and `note` when the distance to default is
  infinite. `mack_chain_ladder`: `note` when `total_cv` is null. `black_scholes` with
  `explain=true`: `explain.degenerate` when a diagnostic is null.
- **`riskpy-mcp`** sends `-32700` / `-32600` error responses for request lines its SDK
  cannot parse (above). It serves through the SDK's own stdio transport as before; only the
  read stream is wrapped.
- **`audit.record()` is per thread.** A call is recorded to the innermost block of the thread
  (or asyncio task) making it; for a thread with no block of its own, such as a worker
  started inside a block, to the most recently entered block still open; then `start()`'s
  ledger; then `RISKPY_AUDIT_FILE`. Single-threaded code, and workers started inside one
  block, record exactly as before. `audit.stop()` no longer ends an open `record()` block.
- **`verify_chain`'s `broken_at`** is always the line's position.
- **Results that move.**
  - `joint_exceedance` and the copula CDFs: wherever 0.8.0 lost digits (above); elsewhere by
    rounding.
  - The Gaussian and t copula CDFs and joint exceedance take about 0.1–2.3 ms instead of
    0.02–0.25 ms (up to about 7 ms in extreme corners; one integral is capped at 40,000
    evaluations, about 40 ms). Nothing loops over them;
    `copula_dependence` calls them once.
  - `norm_ppf` in ¼ < p < ¾: by at most 1.3e-16 absolute. Through it, `mc.Normal` and
    `mc.LogNormal` quantiles and LHS or copula runs that use them move by rounding.
  - CIR prices and curves: by rounding for ordinary parameters; by up to 1.1e-4 relative where
    κτ was tiny (above).
  - Seeded `capital_allocation` results: the copula fixes change none of them (SHA-256 of
    seven seeded results, one per copula, before and after). The `norm_ppf` change moves one
    of the seven, the t copula's, by 1.6e-16 relative.

### ExcelExporter

- **What the C++ core did with templates: nothing.** `ExcelExporter(template=...)` stored
  the name and never opened the file. OpenXLSX's `XLDocument::create` started every
  export from its own blank workbook with one sheet, "Sheet1". 0.9.0 keeps that, so the
  default `UnderwritingApp(excel_template="corporate_layout.xlsx")`, which names a file
  that does not exist, still works.
- The cells are unchanged:
  - labels in row 1 and values from row 2;
  - numbers as numeric cells and strings as shared strings;
  - NaN and ±inf as `#NUM!` error cells;
  - a field missing from the inputs leaves its cell empty, and a batch row without a
    premium gets 0.
- Column strings follow OpenXLSX's address rules. "a", "AAAA", "XFE" or "A$" raise the
  same `RuntimeError` with the same message, and "A1" as a column still means rows 11
  and 12.
- The differential test compared the cells of 2,000 exports read back with openpyxl. All
  were identical.
- Deliberate differences:
  - Control characters in a string are escaped (`_x0001_`). 0.8.0 wrote them raw and
    produced a file that neither Excel nor openpyxl can open.
  - An empty file name, or a directory as the target, raises `RuntimeError`. 0.8.0
    reported success, and either left a stray temporary file or replaced an empty
    directory with the workbook.
  - A failed write is still a `RuntimeError` that leaves an existing file untouched,
    with new wording.
  - The workbook is a minimal SpreadsheetML package. It no longer carries OpenXLSX's
    template theme or document properties (author "Kenneth Balslev", 2019 dates).
- The writer is about 500 lines, with its tests, on the `zip` crate. No maintained pure-Rust crate writes
  `#NUM!` error cells and empty-string cells exactly as OpenXLSX did. rust_xlsxwriter
  writes NaN as the text "NAN" and drops empty strings. umya-spreadsheet would bring
  more than twenty dependencies to write one sheet, and it would only be needed for
  reading templates, which nothing ever did.

### Build, packaging and CI

- `pyproject.toml` builds with maturin (module `riskpy.cpp_underwriter`, manifest
  `rust/python/Cargo.toml`).
- **Removed:**
  - `CMakeLists.txt` and `src/*.cpp`, `src/*.hpp` (22 files, 1,422 lines);
  - the scikit-build-core, pybind11 and OpenXLSX build dependencies;
  - the `[tool.scikit-build]` and `[tool.cibuildwheel]` tables;
  - the CMake and cibuildwheel bits of the Makefile.
- Wheels: linux x86_64 and aarch64 (manylinux), macOS arm64 and x86_64, Windows AMD64.
  Each is one `cp310-abi3` wheel, instead of five per platform.
- The sdist holds `pyproject.toml`, `README.md`, `LICENSE`, `rust/` (with `Cargo.lock`) and
  `riskpy/`, and builds from source with a Rust toolchain. Unlike 0.8.0's, it does not
  carry the tests and docs.
- `ci.yml` keeps its test matrix and builds and installs the wheel with maturin before
  running the suite. A new Rust job runs `cargo test -p riskpy-core` and
  `cargo clippy -- -D warnings` on Linux, macOS and Windows.
- `publish.yml` keeps its file name, triggers and jobs:
  - `guard` also checks that the `rust/Cargo.toml` version equals the pyproject version;
  - the wheels and the sdist come from `PyO3/maturin-action`;
  - `check-dist` runs twine without `id-token`;
  - the token-holding `publish` job installs nothing;
  - `github-release` is unchanged.
- `verify.yml` and `docs.yml` set up a Rust toolchain instead of g++/cmake/ninja.
- Dependabot also watches `rust/` (cargo).
- Every action stays pinned to a full SHA. maturin-action v1.51.0, rust-toolchain and
  rust-cache v2.9.2 are pinned to the SHAs WebCortex uses.
- `verify.py`'s benchmark keys are renamed "Rust MonteCarloSimulator …" and
  "Rust FourierTransform …", so the nightly JSON keys change.

---

## Verified

- **Test suite:** 2,115 passed on CPython 3.12 with every extra, including the MCP SDK. The
  Rust core itself brought 28 new tests (`tests/test_rust_core.py`; 1,596 then, against
  0.8.0's 1,568). The machine-testing fixes add 519:
  - `tests/test_properties_090.py`, 162: the campaign's property tests. Its 30 strict xfails
    (findings 1–14 and 16–20) all pass now; finding 20's is rewritten to pin the documented
    limit.
  - `tests/test_mutation_killers_090.py`, 192.
  - `tests/test_capital_090.py`, 125: the copula fixes against hard-coded mpmath values.
  - `tests/test_fixes_090.py`, 40: the rest of the fixes, including `riskpy-mcp` over stdio.
- **Machine-testing repros:** of the 21 repro scripts, 20 exit 0 against this build. The
  one that does not, for finding 20, accepts a docs change as the fix. The property file also
  passed as a 10× randomized campaign (`RISKPY_PROPS_CAMPAIGN=10`, 157 tests). Five tests were
  left out of that run: they cover the Student-t, gamma, beta and chi-square functions, which
  this release does not touch, and their mpmath oracles take too long at 10×.
- **Golden values:** the mutation-killing tests carry seeded values computed on 0.8.0. All of
  them come from `riskpy.mc` and `riskpy.capital`, which draw from NumPy's Generator in pure
  Python, so the Rust core does not change them. To check that none depends on the core's
  stream, both campaign files were run with every `MonteCarloSimulator` seed permuted: all
  pass, with 123 simulations through the permuted stream. Two values pinned 0.8.0 behaviour
  that 0.9.0 changes on purpose: `LIMITS["capital_cells"]` and the `broken_at` of a line
  without a digest. One assertion in `tests/test_capital.py` pinned a cancelled 0.0: Frank
  θ = −499 at 0.995 is 4.8006269031779e-218, checked against a 600-digit evaluation. In a fresh 3.13 venv with numpy, scipy, pandas, pytest,
  hypothesis, mpmath and matplotlib (no MCP SDK), the same abi3 wheel passes 1,591 and
  skips 5.
- **Python 3.10:** 1,585 pass and 6 fail in `test_capital` / `test_refine_capital`.
  Under NumPy 2.2.6 a matmul raises "divide by zero" warnings, which those tests turn into
  errors. 0.8.0 fails the same 6 tests in the same venv, so the port did not cause them.
- No test pinned a seeded value from the C++ core, so none needed a new number.
- **`riskpy-verify`:** 139 / 139 with the SciPy oracle (125 / 125 with `--no-oracle`).
- **Regression scenarios:** `benchmarks/user_workflows/cases.py` passes 52 / 52.
- **Differential test:** 76,116 calls with no unexplained mismatch. The intended
  differences are each checked against a 50-digit evaluation or a fused-multiply-add
  reconstruction (RESULTS.md, section 1).
- **Distributions:** 32 / 32 sampler checks pass, with KS or χ² and moment z-scores.
  14 / 14 simulation checks pass against closed forms and against 0.8.0 with a two-sample
  KS. Extreme parameters behave as they did in 0.8.0.
- **Rust:** `cargo test -p riskpy-core` passes 26 tests, and `cargo clippy --all-targets
  -- -D warnings` is clean.
- **Packaging:** the sdist builds and installs from source in a clean venv, and
  `twine check --strict` passes on the wheel and the sdist.

## Speed

On an Apple M4, `benchmarks/rust_core/throughput.py` takes the median of 7 rounds, each
the best of 3 calls in a fresh interpreter, with the two cores alternating. Times include
building the returned list.

| workload | trials | 0.8.0 C++ | 0.9.0 Rust | speed-up |
|---|---:|---:|---:|---:|
| aggregate loss λ=5, lognormal | 200,000 | 31.6 ms | 25.5 ms | 1.24× |
| aggregate loss λ=140 | 50,000 | 128.3 ms | 111.7 ms | 1.15× |
| life portfolio n=1,000, shock 0.1 | 200,000 | 22.0 ms | 26.9 ms | 0.82× |
| life portfolio n=50,000 | 200,000 | 28.0 ms | 16.5 ms | 1.70× |
| economic path, 12 steps | 200,000 | 98.3 ms | 38.4 ms | 2.56× |
| health claims λ=10, d=0.3 | 200,000 | 144.5 ms | 63.1 ms | 2.29× |
| catastrophe p=0.05 | 1,000,000 | 21.4 ms | 17.2 ms | 1.24× |
| compound_poisson_pmf, λ=50 | — | 0.70 ms | 0.80 ms | 0.87× |

The two slower rows spend their time in `exp`/`log1p`, for a binomial set up per trial,
and in `sin`/`cos`, for the FFT twiddles. The portable `libm` is slower than Apple's
platform library, and that is the price of the same numbers on every platform. Only this
machine was measured.

---

## Known limits

- **Linux and Windows are untested here.** Everything above ran on macOS arm64; Linux and
  Windows wait for CI. That a seed gives the same numbers there rests on the design:
  integer RNG, the pure-Rust `libm`, no FMA contraction in Rust. The CI pin
  `test_seeded_draws_are_the_documented_stream_bit_for_bit` will check it on each runner.
  The x86_64 claim about the FMA difference could not be checked either: there is no
  x86_64 machine or Rosetta here.
- **The workflows have not run.** `ci.yml` and `publish.yml` have not run on GitHub
  Actions yet, so the first tag should be watched, or rehearsed with `workflow_dispatch`
  and TestPyPI.
- **Excel itself was not tried.** Exported workbooks were checked with openpyxl and with
  the standard-library XML parser, not opened in Microsoft Excel or LibreOffice.
- **Templates are still ignored.** Reading a template, as the name suggests, would be new
  behaviour, and it would need a decision on what to do when the file does not exist (the
  app's default does not).
- **Two workloads are slower:** the inversion-regime life portfolio (0.82×) and
  `compound_poisson_pmf` (0.87×).
- **No rustfmt pass.** rustfmt was not installed on the build machine, so the Rust sources
  have not been through it, and CI does not check formatting.
- **Still open from 0.8.0:** every item in 0.8.0's Known limits except the C++ core item,
  which is fixed here.
- **A ledger whose numbers are re-spelled no longer verifies** (machine-testing finding 20,
  documented rather than changed). The digest covers Python's spelling of numbers, so a ledger
  passed through a tool that writes `9.0` as `9` fails `verify`, though no value changed:
  JavaScript's `JSON.parse` / `JSON.stringify`, Go's `interface{}` decoding, jq 1.6. Spacing,
  key order and escapes do not matter, and Python's `json` and jq 1.7+ keep the spelling.
  - A number-normalising canonical form would fix it, and could keep 0.7 and 0.8 ledgers
    verifying by accepting the old form too.
  - But every ledger written that way would then fail `verify` under RiskPY 0.8, and under any
    other verifier written to the documented format. That is the same false alarm, for the
    commoner case of an auditor on an older install.
  - So the format is unchanged and docs/audit.md now says which tools are safe. A versioned
    digest field would be the way to change it later.
- **Unanswerable MCP lines.** `riskpy-mcp` answers a request whose id it can read from the
  SDK's parse error. A line that is not JSON at all, or valid JSON whose `method` is not a
  string, still gets no reply. The SDK should answer `-32700` itself: an issue for the MCP
  Python SDK, not filed from here. The fix overrides `MCPServer.run_stdio_async` and uses
  its `_lowlevel_server`; an SDK without that attribute is served exactly as the SDK would.
- **Blocks open in several threads.** A thread with no `record()` block of its own records to
  the most recently entered block, which is not necessarily the one that started it: Python
  does not track which thread started which. Run a worker in a copy of its block's context
  (`contextvars.copy_context().run`) to tie it to that block.
- **`capital_allocation` still costs about 0.4 µs a cell**, most of it in the per-element
  normal CDF and quantile. The limit was lowered rather than the cost cut.
- **The campaign itself ran against 0.8.0.** Every finding was re-checked on this build with
  its repro and its test, and the property tests ran at 1× and (all but five) at 10×, but the 270,000-call fuzz
  and the tamper and mutation campaigns were not re-run in full on the Rust core.

## Upgrading

`pip install -U open-riskpy`. Code that pinned a seeded `MonteCarloSimulator` result, or a
seeded `aggregate_loss` tool result, gets new numbers: compare against the distribution,
or re-pin. An agent that ran `capital_allocation` above 5 × 10⁶ trials × lines must lower
`trials`; one that reseeded scenarios with 0 should leave `seed` out of them. Tolerance-based checks are unaffected. To build from a checkout, install Rust
with [rustup](https://rustup.rs), then `pip install .`; CONTRIBUTING.md has the details.

---

# RiskPY v0.8.0 — Release Notes

**Release date:** 2026-11-21  
**Type:** Minor release — fixes from a planned stress test of 0.7.0. Some results change and some inputs are now refused; see Changed  
**Install:** `pip install -U open-riskpy`

---

## TL;DR

0.8.0 is a fix release. Fable planned a stress test of 0.7.0 in seven missions, and a team
of agents ran it. Of 60 raw findings, 13 were refuted on re-checking, and the rest came to 45
distinct defects; one more documentation defect was confirmed during the fixing. With the 10
defects already known before the test, that made 56. Five agents fixed them in parallel, one batch each, and
all 56 are fixed, plus three more found while merging. Three were high severity:
`Model.stress` gave a 99.5% VaR of 20 defaults for a PD shock whose re-run gives 4, a t copula
with a huge `df` hung `riskpy-mcp` from a 70-byte request, and the Frank copula sampler was
wrong above θ ≈ 35. On security: no single MCP request can now hang the server or exhaust its
memory, `riskpy-mcp` honours cancellation, text an agent supplies can no longer forge the
`riskpy-audit` calculation record, and the publish job no longer installs anything while it
holds the PyPI token.

The seven missions covered capital and stress-testing correctness, the older modules, denial
of service through the agent tools, the audit ledger's files and the packaging, upgrades and
concurrency, and literal walkthroughs of the docs and of the agent surface. Nothing found was
memory-unsafe or gave an agent access to files. Every confirmed repro was re-run against the
merged build. The C++ core is unchanged. The suite goes from 935 to 1,567 tests,
`riskpy-verify` passes all 139 checks (125 without SciPy), and the 52 regression-notebook
scenarios all pass.

---

## Security

- **A t copula with a huge `df` no longer hangs.** `copula_dependence`, and
  `StudentTCopula.cdf` / `joint_exceedance`, never returned with df around 1e23 or more and a
  level in the central band. Over MCP, a 70-byte request kept a core busy after the client had
  given up. The t quantile now uses the Cornish–Fisher series in 1/df (Abramowitz & Stegun
  26.7.5) from df = 1e10, and in the central band from df = 1e4, and answers at once for any
  df.
- **The incomplete beta function has a fixed iteration cap** of 20,000 terms, past which it
  raises **RP304**. The old cap grew with √max(a, b) and allowed 3.5e151 iterations at
  df = 1e300.
- **`capital_allocation` with `copula="t"` needs about a seventh of the memory.** At about 230
  bytes a simulated cell, a call at `LIMITS["capital_cells"]` (2e7) would have needed about
  4.5 GB; 2.2 GB was measured at half the limit. The t copula now applies its CDF a block of
  rows at a time: 0.60 GB at the limit, the same as the Gaussian copula, whose own peak falls
  from 1.16 GB to 0.59 GB.
- **`sensitivity` and `scenario_table` have a work budget.** The base run plus every bumped or
  scenario run may ask for no more work than one call of the calculator at its limit. The
  cost is estimated before anything runs, from the sizes `LIMITS` already bounds. A call over
  budget is refused with **RP405**, naming the largest run. In 0.7.0 one in-limits
  `scenario_table` ran `aggregate_loss` 101 times at 10⁸ simulated claims each.
- **`scenario_table` stops starting scenarios after `LIMITS["meta_seconds"]` (20 s).** What
  ran is returned. The rest carry RP405 and are listed under `not_run`.
- **`riskpy-mcp` honours cancellation.** On `notifications/cancelled`, the meta-tools stop at
  the next gap between calculator runs, and the call is recorded with the new code **RP408**.
  The server used to keep computing.
- **`verify` cannot be driven by `sensitivity` or `scenario_table`** (RP108). A scenario
  table of it used to run the whole verification suite up to 101 times.
- **Tool names, argument names and scenario labels are bounded like string values.** Over
  200 characters is refused with RP405, before the "did you mean" search, and the name is
  never echoed back. A 5-million-character tool name used to cost about 370 MB and came back
  in full in the error. An error's `param` is cut to 80 characters.
- **The trace no longer keeps or prints agent-chosen text raw.** `error.param` is capped in
  the trace; a 2 MB argument name used to go into every `riskpy_status` reply for the next
  200 calls. `riskpy-tools trace` (text and `--json`) escapes control characters, as does the
  CLI's error line on stderr, so ANSI or OSC sequences in a name cannot move the cursor or
  retitle the reader's terminal.
- **Agent-supplied text can no longer forge the calculation record.** `riskpy-audit report`
  printed tool names, argument names, error messages and notes into the Markdown as they
  were. An agent could add a fake `## Reproducibility` section, break out of a code span, or
  insert HTML, and the chain stayed intact. Ledger text is now escaped, or put in a code span
  longer than any backtick run inside it. Arguments, results and errors sit in fenced JSON
  blocks. A tool name that is not a real tool's is stored as its repr.
- **`riskpy_audit(check=true)` does a bounded amount of work.** It replayed the whole
  persistent ledger in one agent call: 25 earlier large simulations made one call take 40 s.
  It now replays the most recent 50 entries for at most about 10 s, and the reply says how
  many it covered. `audit.replay()` and `riskpy-audit replay` still replay everything.
- **A crafted ledger cannot make replay record or recurse.** A ledger entry for
  `riskpy_audit` with `check=true` started a nested replay that switched recording back on.
  With `RISKPY_AUDIT_FILE` pointing at the file being replayed, it appended hundreds of
  entries to the evidence under check. Entries for introspection tools are now skipped.
- **A line that repeats a JSON key is reported as damaged.** `verify` hashed the parsed
  entry, and JSON keeps the last of two duplicate keys, so a different `"result"` at the front
  of a line changed what a person reads while `verify` still said intact.
- **The publish job installs nothing.** The job holding the Trusted Publishing OIDC token ran
  an unpinned `pip install --upgrade twine`. It now only downloads the built artifacts and
  runs the SHA-pinned `pypa/gh-action-pypi-publish`. `twine check --strict` moved to a new
  `check-dist` job with no publishing rights.

---

## Fixed

### Capital, copulas and the Student t

- **Student-t quantile and CDF at large df.** `t_ppf` rounded df/(df + t²) to 1, so it was
  wrong from df ≈ 1e12: the t copula's joint exceedance was 1.4% from its Gaussian limit at
  df = 1e16. It now matches 60-digit mpmath to 6e-15 relative for df from 0.5 to 1e300.
  - From df ≈ 1e17 every t-copula uniform was exactly 0.5, which made `capital_allocation`
    degenerate. At df = 1e12, 1e20 and 1e300 it now gives 385.67, the Gaussian figure.
  - `t_cdf` is exact just below df = 1e4. It no longer raises "math domain error" for a
    tiny |t|, or returns NaN for a huge one.
  - **`mc.StudentT.cdf`** had the same defect: 3e-5 relative error at df = 1e12, and 0.5
    everywhere from df ≈ 1e17. It now uses the same CDF, within 1e-12 of mpmath (relative to
    the tail) for df from 4 to 1e20.
- **t copula at tiny df.** Below df = 0.2 the chi-square mixing variable is drawn in log
  space. At df = 0.001 it underflowed in 70% of rows, sending them to a corner of the unit
  square. The marginals are now uniform, and Kendall's tau matches 2/π·asin ρ, down to
  df = 1e-300. A quantile beyond the largest double is ±inf instead of a bare "math domain
  error", and the copula's `cdf` refuses it with RP304.
- **Frank sampler at large θ.** With two risks, the upper tail lost its precision above
  θ ≈ 35, and `capital_allocation` reported a TVaR about three times the comonotone bound:
  1,275 against 421 at θ = 40. With three or more risks, Kendall's tau stuck at 0.897 for
  every θ above about 37. Both are now correct; the tests go to |θ| = 500.
- **Clayton sampler at large θ.** The Gamma(1/θ) frailty underflowed to zero, and the row was
  clipped to 1e-16. It is now drawn in log space from θ = 15, and any finite θ works.
- **Gumbel CDF and joint exceedance near 1.** (−ln u)^θ underflowed. At θ = 50 the joint
  exceedance was 1.4% out for levels above 1 − 3e-7, and from θ = 100 it returned the
  comonotone answer. Both now match 60-digit mpmath to 4e-16 at every θ and level tested.
- **`FrankCopula.from_kendall_tau`** works for any non-zero τ up to 0.99. Below |τ| ≈ 1e-7 it
  failed with a bare `ValueError: no sign change`.
- **Euler VaR allocation.** `allocate(..., measure="var")` scaled every contribution by
  VaR / (window total). For a hedged book with a VaR near zero, that multiplied each line by
  an arbitrary factor and could flip signs. The residual is now shared by Cov(Xᵢ, S)/Var(S),
  and an atom at the VaR is averaged whole. Positive books move by under 0.1 standard error.
- **Coded errors instead of bare ones.**
  - A ragged correlation matrix is **RP100**, text entries **RP404**, and NaN or infinite
    entries **RP101**. The messages are the same whether `riskpy.capital` or `riskpy.mc`
    catches them.
  - A text column in `allocate` is **RP404**.
  - Losses whose sum overflows are **RP304**, instead of `inf` with a warning.
  - `betainc_vec` returns NaN for a NaN input, instead of uninitialised memory.
- **Docstring examples** give the right digits: `spearman_rho()` 0.48258, the Gumbel joint
  exceedance 0.00294.

### Monte Carlo and stress testing

- **`Model.stress` with inputs that repeat a value.** A `Distribution` shock on a default
  flag, a claim count or a line with claim-free years broke ties by trial number. Inside each
  tie group the redrawn values ignored the other inputs, and several tied variables shocked
  together became comonotone. With 20 obligors stressed from a 2% to a 5% PD, the 99.5% VaR
  came out at 20 defaults instead of 4. Ties are now ordered by the dependence that drew
  them: the copula's uniform, the `correlate` normal score, or an independent tie-break.
  Under `copula=`, the stressed column is exactly what a same-seed re-run with the new
  marginal draws.
- **`Model.stress` results no longer depend on scenario order.** Each variable's fresh sample
  comes from its own stream, derived from the seed. Before, listing another scenario first
  changed ΔTVaR from 1,422,149 to 1,443,578.
- **A callable shock gets a copy of the draws**, so `x *= 2` inside it cannot leak into the
  base or later scenarios.
- **`sampling="lhs"` now works with `copula=`.** It was ignored without a warning. Each
  variable keeps the copula's ranks and is moved into its stratum. In the stress test's
  example, the spread of the mean across seeds fell from 0.46 to 0.0025.
- **`Result.reverse_stress(level)` takes exactly the worst `1 − level`.** It included the
  VaR trial too: 501 trials for the worst 0.5% of 100,000. The tail is now weighted as
  `Result.tvar` weights it, so `output_mean == tvar(level)`, with or without ties.
- **Correlation matrices with an infinite entry are refused** (RP101). They passed
  validation, after which `GaussianCopula` produced NaN uniforms and `StudentTCopula` a
  constant 0.5.
- **`Result.convergence()` on a one-trial run** returns one point instead of raising
  `IndexError`.
- **`Normal(mean, -0.0)` and `LogNormal(mu, -0.0)`** sample, instead of failing in NumPy.
- **`Poisson(1e308)` and `NegativeBinomial(3, 1e-300)`** raise RP304 naming `mean` or `p`
  when sampled, instead of NumPy's bare `ValueError`.

### The audit ledger

- **One very long ledger line no longer stalls every later call.** Finding the last entry was
  quadratic in the line's length, under the global audit lock. A 20 MB line made the next call
  of any kind take minutes. The tail is now read once from the end, and a ledger remembers
  where the file ended.
- **A torn last line no longer swallows the next entry.** After a crash mid-write, the next
  entry was glued onto the partial line, `seq` restarted at 1, and `verify`, `replay` and
  `report` refused the whole ledger. The newline is now restored in the same write, `seq`
  continues from the last good entry, and `verify` reports the damaged line.
- **`verify`, `replay`, `report` and the status read a damaged ledger** instead of refusing
  it. A line that is not UTF-8, not JSON, or nested too deeply counts as a break at that
  line, and the entries around it are still processed. `audit.load()` still refuses such a
  file, now always with RP100.
- **Replay no longer reports false drift.** NaN and ±inf were stored as `null`, and bytes
  and NumPy arrays were flattened, so a refused call could replay as a different error or a
  success. Such values are now stored as small `"$riskpy"`-tagged objects that replay turns
  back into the original. Plain JSON arguments are stored exactly as before.
- **A successful call is not dropped when its arguments cannot be serialised.** It is
  recorded with a chained placeholder, which replay skips. `write_failure_reasons` says why
  any write failed; before, the status blamed an unwritable folder.
- **`riskpy-audit` answers with a coded line, never a traceback.** An unwritable
  `report -o` is RP505, anything unexpected RP900, and a closed pipe ends quietly.
- **`python -m riskpy.audit replay` no longer records the calls it replays.**

### Agent tools and CLIs

- **`sensitivity` on a simulation no longer differences sampling noise.** For a calculator
  with a seed, the default bump is now 1% of the value (1% of the distance to 0 or 1 for a
  confidence level). It was 0.0001 × the value, which gave −12,566 for a claim-frequency
  derivative whose true value is 1,000.
- **Deeply nested arguments are refused with RP405** past `LIMITS["depth"]` (32). A 2,000-deep
  scenario override returned RP900 RecursionError.
- **A bare "math domain error" is RP304 with a hint.** `short_rate_zero_bond` names `T` when
  the price underflows to 0. The `black_scholes` tool with `explain=true` no longer fails
  when S/K underflows.
- **`riskpy-tools call` warns (RP505) when the ledger could not record the call.**
  **`riskpy-mcp`** exits with a one-line RP505 at start-up if its ledger cannot be opened for
  appending.
- **`riskpy-context`** survives a cp1252 console and a closed pipe, and reports an unwritable
  `-o` as RP505. It now lists constructor signatures, each class's own summary and every
  method, and has a worked example. **`riskpy-verify`** refuses an unknown `-m` module and an
  unwritable output path before running the suite.
- **`option_greeks`' description states its units**: vega and rho per percentage point,
  theta per calendar day.
- **`capital_allocation` correlation-shape errors say what was wrong**, and name a short row
  (`correlation[0]`).
- **The `docs/agents.md` "Tools that drive other tools" example** runs on its own.

### Older modules, the app and the docs

- **`quant.heston_price` reaches Black–Scholes as the vol-of-vol vanishes.** Below xi ≈ 1e-7
  the characteristic function lost every digit: an at-the-money call priced at 38.65 with
  xi = 1e-9, against 9.41. It now agrees to about 1e-10 down to xi = 1e-12.
- **`rates.cir_zero_bond` with a tiny `sigma`** returned 0.0 or raised `ZeroDivisionError`.
  It now takes the exact σ → 0 limit.
- **Short-rate bond prices that overflow raise RP304**, naming the parameter responsible,
  instead of a bare `OverflowError`.
- **No "math domain error" when spot over strike underflows.** `black_scholes`, `greeks`,
  `implied_vol`, `heston_price` and `credit.merton` take ln S − ln K.
- **`implied_vol` validates its arguments before using them**, and `norm_cdf` / `norm_pdf`
  check theirs. `T=None` used to be a bare `TypeError`.
- **The VaR helpers take one series.** `historical_var`, `parametric_var` and
  `expected_shortfall` refuse a 2-D `returns` (RP100). They used to pool the columns into one
  sample without a word.
- **`UnderwritingApp.set_premium_column` moves the column.** A second call added a second
  premium column.
- **Tutorials 3 and 4 run as written.** The test suite now runs every tutorial.

---

## Changed

### Results that change

- **`Model.stress` with a `Distribution` shock** gives different numbers. Tied inputs keep
  their dependence, and continuous shocks draw from a per-variable stream. The base `Result`
  is unchanged and still equals `Model.run` on the same seed.
- **`Result.reverse_stress(level)`** counts one trial fewer (500, not 501, at 0.995 on
  100,000 distinct outputs), and its means change to match `tvar(level)`.
- **`sampling="lhs"` with `copula=`** now really stratifies, and draws n extra uniforms per
  variable.
- **`sensitivity`'s default bump** on `aggregate_loss` and `capital_allocation` is 1% of the
  value. Replaying a 0.7.0 ledger that holds such calls will show drift.
- **Seeded copula samples.**
  - The random draws stay the same, but some values change because the old ones were
    inexact. t-copula uniforms move by at most 2e-11 at df = 4, and up to 2.6e-7 near
    df = 1e4. Frank two-risk draws move in the deep upper tail.
  - The stream itself changes for t copulas with df < 0.2, Clayton with θ ≥ 15, and Frank
    in three or more dimensions with θ ≥ 25.
  - Gaussian, Gumbel, Clayton (θ < 15) and Frank (θ < 25) samples are bit-for-bit
    unchanged. The 482.9 t-copula TVaR in the capital docs, and every accuracy figure in
    `benchmarks/capital/RESULTS.md`, are unchanged.
- **`allocate(..., measure="var")`** contributions change by under 0.1 standard error on a
  positive book, and materially (now correctly) on a hedged one.
- **`quant.heston_price`** moves by up to 1.3e-4 at xi = 1e-4, and by under 4e-10 at ordinary
  vol-of-vol, each time towards a 60-digit evaluation.
- **`GumbelCopula.cdf` / `joint_exceedance`** change near level 1 and at large θ.
- **Student t values** (`_special.t_ppf`, `t_cdf`, `mc.StudentT.cdf`) change in the last
  digits, and the incomplete beta for max(a, b) ≥ 100 by up to 2e-13.

### New refusals

- **Numbers must be numbers.**
  - Numeric arguments in `quant`, `rates`, `credit`, `life` and `mc`, `var`/`tvar` levels,
    `percentile`, and `correlate` refuse booleans (`numpy.bool_` too), numeric strings,
    bytes and `None` with **RP101**. Before, `black_scholes(S="100", ...)` priced and
    `Normal(True, 1)` had mean 1.0.
  - An integer too large for a double is RP101, not `OverflowError`.
  - NumPy integer and float scalars, 0-d numeric arrays, `Fraction` and `Decimal` are still
    accepted.
  - `credit_portfolio_loss(rho="0.1")` is now refused.
- **Whole-number counts and valid seeds** in `simulate`, `Model.run` / `sample` / `stress`, the
  path generators, `credit_portfolio_loss` and `bootstrap_chain_ladder`.
  - `trials` and `steps` of 2.5, `True` or `"100"` are **RP107**.
  - A negative seed is **RP102**, and any other bad type RP107.
  - NumPy `Generator` and `SeedSequence` objects still work.
  - `Model.sample(0)` is refused.
- **`Binomial(2.5, p)` is refused** (RP107); it was silently `Binomial(2, p)`. A NaN
  probability is RP101 (it was RP103).
- **`heston_price` with `kappa <= rho·xi`** raises RP113, instead of `ZeroDivisionError`.
- **`StudentTCopula` refuses df below 1e-300** (RP102). **`aggregate_capital`** refuses a pair
  listed in both orders with different values (RP113). **`allocate`** refuses `names=` with a
  DataFrame (RP113), where it used to ignore it.
- **`mc.Beta(a, b).cdf` with a and b around 1e11 or more** can now raise RP304 near the
  switch point, because of the new iteration cap, instead of slowly returning a value.
- **A long tool name** is now InputError RP405, no longer UnknownNameError RP401.
- **`riskpy-mcp` will not start** if the ledger named by `--audit` or `RISKPY_AUDIT_FILE`
  cannot be opened for appending (RP505), so a stale `RISKPY_AUDIT_FILE` now stops the
  server. When it can, an empty ledger file is created at start-up.

### New and changed API

- `verify_chain(source, expected_head=None, expected_entries=None)`, and
  `riskpy-audit verify --head HEX [--entries N]`. These detect entries cut off the end or
  appended after the head you quoted, which a valid chain alone cannot show. The calculation
  record ends with `riskpy-audit verify --head <head> LEDGER.jsonl`.
- `riskpy-audit report` puts arguments, results and errors in fenced JSON blocks, instead of
  inline code. Anything that parsed the old `Arguments: \`...\`` lines needs to adapt.
- `audit.status(check=True, replay_last=50, replay_seconds=10.0)`, `ReplayReport.replayed`,
  `Ledger.failure_reasons`, and `write_failure_reasons` in the status and the `riskpy_audit`
  tool. Recorded error messages are cut to 1,000 characters.
- New `LIMITS` keys `depth` (32) and `meta_seconds` (20), and a new error code, RP408 (call
  cancelled). `scenario_table` results gain `not_run` when the time allowance runs out.
- NumPy scalars are accepted throughout `riskpy.capital` and as pinned `Model.stress` shocks.
  A 2×2 correlation matrix needs no NumPy.
- `riskpy-context` class lines carry the constructor signature, and `describe()` class
  entries gain a `signature` key.
- New private helper `riskpy._special.t_cdf_vec`.

### Speed

Re-measured with `benchmarks/capital/run.py` (same Python and SciPy as the 0.7.0 figures):
recording a call to a
ledger file takes 58 µs instead of 81 µs; `audit.verify_chain` on 10,000 entries takes 65 ms
instead of 54 ms, and `audit.replay` 351 ms instead of 319 ms. `black_scholes` is about 17%
slower per call (0.54 µs instead of 0.46 µs) because of the stricter number check, and
`heston_price` about 20% faster.

---

## Known limits

Left for a later release:

- **C++ core.** `ActuarialMath.present_value` / `future_value` lose digits for tiny rates,
  and accept negative periods and NaN or infinite payments. Fixing either needs a core
  rebuild that CI builds and tests; this release changes only Python.
- **`mc.StudentT.ppf` at very large df.** It is accurate to 1.6e-8 up to df = 1e8 but loses
  digits beyond: 1.6e-4 relative at df = 1e12, and wrong from about df = 1e14. Use `Normal`
  at such df. (`StudentT.cdf`, `_special.t_ppf` and the t copula are exact.)
- **Not every input gives a coded error yet.** `life.annuity_certain(n=10**400)` and trial or
  step counts of 10**400 still raise `OverflowError` or NumPy errors, and a `YieldCurve` whose
  discount factor underflows still fails in its constructor.
- **The work budget is an estimate.** Closed-form calculators count as free, so the 20 s
  allowance is their backstop. A single calculator run cannot be interrupted by MCP
  cancellation; the meta-tools stop between runs.
- **The ledger records a refused call's arguments in full**, as it records every call, so an
  agent can still grow the ledger by the size of its requests.
- **RP304** is used for non-convergence of the incomplete beta, though its catalogue title
  is "Numerical overflow".
- **Publishing.** The PyPI Trusted Publisher still has no protected GitHub environment.
  Adding `environment: pypi` to the workflow needs the environment created on GitHub and on
  PyPI first.
- **Optional hardening not done:** a tools-layer cap on t-copula df; fencing and capping MCP
  prompt arguments; a keyword-only `seed` on `Copula.sample`; path redaction; `riskpy-explain`
  accepting tool names; an HMAC key for the ledger (until then, keep the head somewhere else).
- **Not verified:** three documentation findings from the stress test (the README quickstart
  on a NumPy-free install, `reserving.genins()`'s message without NumPy, and
  `riskpy-tools trace` after a CLI call in another process). The stress test did not probe
  `viz` or the Tk GUI beyond their existing tests, and nothing was run on Windows or Linux.

---

# RiskPY v0.7.0 — Release Notes

**Release date:** 2026-11-20  
**Type:** Minor release — economic capital, stress testing, an audit ledger, MCP resources and prompts. No existing result changes  
**Install:** `pip install -U open-riskpy`

---

## TL;DR

0.4.0 made RiskPY callable by agents, 0.5.0 made its errors actionable, and 0.6.0 made its
numbers right in the corners. 0.7.0 adds the layer that sits on top of single-risk
calculations: how risks combine, what a stress does to them, and how to prove afterwards
what was computed.

- **`riskpy.capital`** — five copulas with closed-form Kendall's tau and tail dependence,
  a nearest-correlation repair, variance–covariance aggregation, and Euler allocation of
  TVaR or VaR to lines of business. `riskpy.mc` has had a `copula=` argument since 0.3 with
  nothing in the library to pass to it; now there is.
- **Stress testing** — `Model.stress` runs scenarios on the base run's own random draws,
  and `Result.reverse_stress` reports the scenario behind the worst outcomes. For agents,
  `sensitivity` and `scenario_table` bump and revalue *any* calculator.
- **`riskpy.audit`** — every tool call recorded in full to a SHA-256 hash-chained ledger
  that can be verified, replayed against the installed version, and written up as a
  calculation record (`riskpy-audit`).
- **MCP resources and prompts** — the conventions, the error catalogue and the context pack
  as resources; four step-by-step procedures as prompts.

Six new calculators are tools (33 in all) and there is one new introspection tool. The
suite goes from 857 to 935 tests and `riskpy-verify` from 111 to 125 checks (139 with
SciPy).

---

## New

### Economic capital (`riskpy.capital`)

```python
from riskpy.capital import GumbelCopula, StudentTCopula, aggregate_capital, allocate, nearest_correlation

StudentTCopula(0.5, df=4).tail_dependence()       # TailDependence(lower=0.2532, upper=0.2532)
GumbelCopula(2.0).joint_exceedance(0.995)         # 0.00294: both beyond their 1-in-200, 117× independence

losses = book.sample(400_000, seed=1, copula=GumbelCopula(1.5, dim=3))    # any riskpy.mc Model
alloc = allocate(losses, level=0.995)             # Euler (co-TVaR) contributions; they add up to the total
```

- **Copulas:** `GaussianCopula`, `StudentTCopula`, `ClaytonCopula`, `GumbelCopula`,
  `FrankCopula`.
  - Each has `sample`, `kendall_tau`, `tail_dependence`, `cdf`, `joint_exceedance` and
    `from_kendall_tau`. `GaussianCopula` also has `spearman_rho`.
  - Gaussian and t take a correlation or a full matrix. The Archimedean ones take `dim`, and
    Clayton and Gumbel take `survival=True` to swap the tails.
  - All of them plug into `Model.run(copula=...)`, `Model.sample` and `simulate`.
  - `empirical_tail_dependence(x, y, level)` measures it on data.
- **`nearest_correlation(matrix)`:** Higham's (2002) alternating projections. It reproduces
  his published example to four decimals and returns a valid matrix unchanged. The error
  `riskpy.mc` raises for a non-positive-semi-definite matrix has pointed at this function
  since 0.3; it now exists.
- **`aggregate_capital(standalone, correlation)`:** total = √(c′Rc), with the
  diversification benefit and each risk's Euler contribution. Pure Python.
- **`allocate(losses, level, measure, method)`:** capital for simulated losses, split
  between lines.
  - `measure` is `"tvar"` or `"var"`; `method` is `"euler"`, `"covariance"` or
    `"standalone"`.
  - The total equals `Result.tvar(level)` on the same sample, and the contributions add up
    to it to rounding error (measured: at most 5e-14 on four million trials).
  - A point mass at the quantile is counted only for the part of it in the tail.
  - `Allocation.plot()` and `Aggregation.plot()` draw the existing `viz.allocation` chart.

How much the copula matters, for three lognormal lines (means 100 / 60 / 40) at the same
seed and 400,000 trials: the 99.5% TVaR is 446.7 under a Gaussian copula with correlations
0.5 / 0.25 / 0.25, 482.9 under a t copula with that matrix and 4 degrees of freedom, and
533.8 under a Gumbel copula with θ = 1.5.

### Stress and scenario testing

```python
stress = model.stress({
    "inflation 8%": {"inflation": 0.08},                       # a number pins the input
    "claims +20%":  {"claims": lambda x: 1.2 * x},             # a callable transforms the draws
    "heavier tail": {"claims": Compound(Poisson(120), LogNormal(8.5, 1.4))},   # a distribution, at the same ranks
}, trials=100_000, seed=42)
stress.delta("inflation 8%", "var", 0.995)

result.reverse_stress(0.995).scenario      # {input: its mean in the worst 0.5% of trials}
```

- **`Model.stress(scenarios, ...)`** returns a `StressResult`: the base `Result`, one
  `Result` per scenario, `delta`, `worst`, `summary`, `to_dict`, `to_frame`.
  - Every scenario shares the base run's draws. Measured over 20 seeds of 100,000 trials,
    for a one-point inflation shock: the estimated change in the mean had a standard
    deviation of 1,215 from two independent runs and 8.5 from `stress`.
  - A `Distribution` shock redraws the input at the base draw's ranks, so correlations and
    copulas are preserved.
- **`Result.reverse_stress(level, threshold, tail)`** returns a `ReverseStress`: each
  input's mean in the tail, its shift in standard deviations, and where that sits in the
  input's own distribution.

### `sensitivity` and `scenario_table`: tools that drive other tools

```bash
riskpy-tools call sensitivity '{"tool": "black_scholes", "parameter": "S",
    "arguments": {"S": 100, "K": 100, "T": 1, "r": 0.05, "sigma": 0.2}}'
# derivative 0.63683 (the delta), second_derivative 0.018762 (the gamma), elasticity 6.09
```

- **`sensitivity`** returns the first and second derivative and the elasticity of every
  numeric output with respect to one input, by central differences.
  - It falls back to a three-point one-sided difference when a bumped value is refused.
  - A whole-number parameter is bumped by 1.
  - A simulation without a seed is refused (RP113), because the differences would be noise.
- **`scenario_table`** runs a calculator under named sets of overrides and gives the change
  and relative change of every output. A scenario the calculator refuses is reported under
  its label with the coded error, and the others still run.
- The inner call is checked exactly as a direct call is, so `sigma: 20` is still RP105.

### The audit ledger (`riskpy.audit`, `riskpy-audit`)

```bash
RISKPY_AUDIT_FILE=run.jsonl riskpy-tools call black_scholes '{...}'
riskpy-mcp --audit run.jsonl
riskpy-audit verify run.jsonl      # intact: 12 entries, head 9c1f0b52…
riskpy-audit replay run.jsonl      # 11 matched, 0 drifted, 1 skipped
riskpy-audit report run.jsonl -o record.md --check
```

- Each line is one call: tool, full arguments, the result or the error, timing, the RiskPY
  and Python versions, the previous entry's digest and its own.
- **`verify_chain`** detects an edited argument or result, and a removed, inserted or
  reordered entry, and names the first entry affected.
- **`replay`** recomputes every call and lists what matched, what drifted (with the path
  and both values) and what could not be recomputed. Use it before signing off a report, and
  after an upgrade to see which reported numbers changed.
- **`report`** writes a Markdown calculation record.
- In Python: `audit.record(path)` (a context manager), `audit.start` / `audit.stop`,
  `audit.status`.
- The **`riskpy_audit`** tool gives an agent the head digest to quote with its numbers.
- Recording `black_scholes` to a ledger file takes about 80 µs a call against 20 µs without
  (measured, `benchmarks/capital/RESULTS.md`). A ledger that cannot be written never fails
  the calculation; the failure is counted.

Limits, stated in the docs: a simulation run with `seed=0` is recorded but cannot be
replayed; the chain proves internal consistency, so keep the head somewhere else; one
writer at a time.

### MCP resources and prompts

- **Resources:** `riskpy://context`, `riskpy://conventions`, `riskpy://errors`,
  `riskpy://tools`, `riskpy://audit`, and the template `riskpy://explain/{topic}`.
- **Prompts:** `capital_model`, `reserve_review`, `stress_test`, `audit_trail`. Each is a
  numbered procedure naming the tools to call, and a test checks that every tool a prompt
  names exists.
- Both are available without MCP: `mcp_server.read_resource(uri)` and
  `mcp_server.render_prompt(name, ...)`.
- `riskpy-mcp --audit FILE` records the session.

### Six new calculators, one new introspection tool

| tool | what it does | needs |
|---|---|---|
| `capital_aggregate` | standalone capital + correlation matrix → diversified total and contributions | — |
| `capital_allocation` | lognormal or normal lines joined by a copula → TVaR or VaR, allocated | NumPy |
| `copula_dependence` | Kendall's tau, tail dependence and joint exceedance of a copula | — |
| `nearest_correlation` | repair a correlation matrix | NumPy |
| `sensitivity` | derivatives and elasticities of any calculator | — |
| `scenario_table` | any calculator under named what-ifs | — |
| `riskpy_audit` | the ledger's status and head digest; optionally a replay | — |

`riskpy_explain` knows the formula and conventions of each. New limits in `tools.LIMITS`:
100 risks, 2 × 10⁷ simulated cells (trials × lines), 100 scenarios.

---

## Changed

- **A `Compound` input now works with `copula=`.** It has no quantile
  function, so it is simulated and its values are placed in the order of the copula's
  column. In 0.6.0 this raised `NotImplementedError`.
- **The context pack** (`riskpy-context`) lists `riskpy.capital` and `riskpy.audit` and has
  four more conventions: the two ways of declaring dependence and what number each takes,
  the sign and additivity conventions of capital, shared draws in stress tests, and quoting
  the ledger head.
- **`riskpy-verify`** has a `capital` module: 14 checks, 9 of which run without NumPy.
- **`tools.status()`** (and `riskpy_status`) reports `audit_file`.
- Tool arguments typed as objects are now checked: a non-object is RP404.

No existing calculator, distribution or tool changes its results. `riskpy.mc` was compared
with 0.6.0 on seven sampling configurations (random and Latin hypercube, with and without
correlations, looped formulas, a user-supplied copula) and returns identical arrays.

---

## Verified

Every new number is checked against a source the library had no hand in
(`tests/test_capital.py`, `tests/test_stress.py`, `tests/test_audit.py`, 78 tests):

- the Gaussian copula CDF against SciPy's bivariate normal and Sheppard's formula; the t
  copula CDF against a chi-square mixture integral;
- the Clayton and Frank CDFs against 700-digit decimal arithmetic, for θ from 1e-9 to 5,000;
- all thirteen sampler configurations: uniform marginals, Kendall's tau against its closed
  form, joint probabilities against the copula CDF;
- `nearest_correlation` against Higham's published matrix;
- `allocate` on a ten-trial sample worked by hand, on a sample with an atom, and against
  the closed form for jointly normal losses (worst error 0.021 on contributions of 15.04
  and 7.01 at a million trials, over ten seeds);
- `reverse_stress` against the conditional mean of a normal input given a normal total;
- `sensitivity` against the Black–Scholes delta, gamma, vega, volga and rho, and against a
  bond's price differentiated by hand;
- the ledger's digests against `hashlib` on the documented canonical form.

`benchmarks/capital/run.py` regenerates the accuracy and timing tables in
`benchmarks/capital/RESULTS.md`.

---

## Upgrading

Nothing to change. To start recording an agent's session, add `--audit FILE` to the
`riskpy-mcp` command in the client configuration, or set `RISKPY_AUDIT_FILE`.

---

# RiskPY v0.6.0 — Release Notes

**Release date:** 2026-10-21  
**Type:** Minor release — accuracy and edge-case fixes, `mc.Compound`, and a few deliberate behaviour changes  
**Install:** `pip install -U open-riskpy`

---

## TL;DR

A stress-testing pass on every module, checked against SciPy, mpmath (where SciPy is itself
wrong) and closed forms, found about forty bugs: wrong answers in extreme but legal inputs,
silent NaNs, hangs, and a few everyday numbers that were slightly off. All of them are fixed.
A new notebook, `benchmarks/user_workflows/regression.ipynb`, runs 52 real-use scenarios in
both versions. 0.5.2 fails 44 of them and 0.6.0 fails none. On 625 ordinary inputs, results
match 0.5.2 to about 1e-14, apart from the changes listed below.

`riskpy.mc` gains `Compound(frequency, severity)`, the sum of N independent claims. The
headline example in the README and docs used `claim_count * severity`. That multiplies a
single claim size by the count, and for the documented book it put the 1-in-200 loss at
34 million instead of 4.5 million. The examples now use `Compound`.

---

## Results that change

- **`cds_par_spread`**: protection and premium accrual are now integrated exactly. Everyday
  spreads move by up to about 3e-5. Extreme hazard and recovery inputs were off by as much
  as 84%.
- **`implied_vol`** is about 460× closer to the true volatility on ordinary prices, and it
  now converges for deep in- and out-of-the-money options. Across a smile with strikes from
  25 to 400, 23 of 41 strikes used to be off by more than 1e-6.
- **`Result.tvar` and the `aggregate_loss` tool's `tvar_0.995`** are now expected shortfall
  (Acerbi–Tasche). This equals "mean beyond VaR" when the distribution has no atom at the VaR,
  and stays correct when it does, for example when there are many zero-loss years.
- **Negative-binomial claim counts in the C++ health simulation** now come from a true
  gamma–Poisson mixture.
- **`ExposureRating` lognormal curves** now use the exact loss elimination ratio.

## Now raise instead of returning a misleading number

- `implied_vol` raises **RP301** or **RP302** when the price cannot pin down a volatility (at
  the intrinsic floor, or when vega is too small to resolve it), instead of returning an
  arbitrary sigma.
- The Basel IRB formula raises **RP100** for non-retail exposures with PD below 1e-5, where
  the formula is outside its calibrated range. Retail classes are unchanged.
- Calculators whose result overflows raise **RP304**. Previously they returned `inf`, or
  `null` through the tools. This covers discount factors, annuities and bond analytics with
  huge inputs.
- `LossTriangle` raises an error for a development column of zeros followed by a positive
  one, instead of dividing by zero.

## Fixed: numerics

- **Special functions:**
  - The incomplete gamma and beta functions use Stirling-form prefactors, and their
    iteration caps grow with √a. Large shapes no longer lose digits or run out of iterations.
  - `beta_function` keeps the sign of the gamma functions.
  - `trigamma` handles tiny arguments.
- **Student-t:**
  - `t_ppf` is solved in log space with a separate central branch. It is accurate just off
    the median, in the extreme tails, and for huge degrees of freedom, and it returns ±inf
    only when the quantile is beyond double range.
  - `t_cdf` uses Hill's expansion for df ≥ 1e4.
- **Chi-squared and normal quantiles:**
  - `chi2_ppf` uses log-space root finding with a Wilson–Hilferty bracket. It is accurate in
    both tails, down to subnormal quantiles, and faster than 0.5.2.
  - `norm_ppf` adds a Halley refinement step and an asymptotic branch for p < 1e-300.
- **Rates:**
  - `discount_factor` and `zero_rate` stay exact at very high compounding frequencies,
    through `log1p` and `expm1`.
  - `vasicek_zero_bond` uses a series expansion when κτ is small, so it stays continuous as
    κ → 0.
  - `YieldCurve.shift`, `vasicek_curve` and `cir_curve` keep their analytic form.
- **Options:**
  - `norm_cdf` uses `erfc` in the tails.
  - `black_scholes` never returns a negative price.
  - The Greeks at sigma = 0 use the deterministic forward.
  - `heston_price` returns intrinsic value at T = 0.
- **Credit:** the Merton debt value is computed directly with a log-space normal CDF, so it
  is accurate for very safe firms.
- **Life:**
  - Annuities use `expm1` forms, so i → 0 is exact.
  - Gompertz and Makeham survival are computed in log space.
  - `TransitionMatrix` powers renormalise their rows.
  - `from_lx` is fixed.
- **Monte Carlo and reserving:**
  - Gamma and Beta quantiles stay monotone for tiny shapes.
  - The ODP bootstrap with φ = 0 skips process noise instead of producing NaN.
- **C++ core:**
  - The FFT grid is sized from λ, with wrap-around detection and a 2^24 cap.
  - NaN-safe input checks throughout.
  - `simulate_*` releases the GIL, so other Python threads keep running during a long
    simulation.

## Fixed: agent tools and CLI

- Whole-number floats such as `trials: 2000.0` from JSON are accepted where an integer is
  expected.
- `bootstrap_yield_curve` bounds the frequency × maturity work, so it raises RP405 instead
  of hanging.
- `convert_rate` rejects absurd compounding strings with RP405, and non-ASCII digits with
  RP108.
- `verify` de-duplicates its module list and rejects an empty one (RP111).
- `trace` rejects a negative limit.
- The trace file survives lone surrogates in tool names and arguments.
- `riskpy-tools trace --json` emits strict JSON.
- The CLI reports pathological JSON (very deep or very long) as RP406 instead of a
  traceback.
- Validation is tightened in credit, life, mc and reserving:
  - bools are rejected where numbers are expected;
  - NumPy scalars and 0-d arrays are accepted;
  - a radix must lie in [1e-300, 1e300];
  - a DataFrame triangle containing strings raises RP502.

## Added

- `riskpy.mc.Compound(frequency, severity)`:
  - It is vectorised, uses the run's seed, and stratifies the counts under
    `sampling="lhs"`.
  - It works with `correlation=` and has exact (Wald) moments.
  - It matches the C++ `simulate_aggregate_loss` to within Monte Carlo error.
- Stress test suites: `tests/test_stress_numerics.py`, `test_stress_credit_life.py`,
  `test_stress_core_reserving.py`, `test_stress_agent_surface.py` and
  `test_user_workflows.py`.
- `benchmarks/user_workflows/`: the regression notebook against the published 0.5.2, its
  52 scenarios with independent reference values, and the script that rebuilds it.

## Speed

- `black_scholes` takes 0.49 µs, against 0.40 µs in 0.5.2.
- `chi2_ppf` is faster than in 0.5.2.
- `cds_par_spread` takes about 30 µs, against 6 µs, because it now integrates exactly.
- `implied_vol` takes about 22 µs, against 13 µs, because of its tighter stopping rule and
  identifiability check.

---

# RiskPY v0.5.2 — Release Notes

**Release date:** 2026-10-17  
**Type:** Patch release — fixes found by a second round of testing (0.5.1 from PyPI)  
**Install:** `pip install -U open-riskpy`

---

## TL;DR

0.5.1 was installed from PyPI on Python 3.10, 3.12 and 3.13 and tested where the first round
did not look: the library API directly (not the tools), exception behaviour, thread and
process safety of the call trace, the MCP server under 1,200 pipelined requests, every
documented example and command, and the published wheels. Results are bit-identical to 0.4.0
on 268 sampled computations (the seeded C++ core included); the only numerical difference
from 0.5.0 is the parametric expected shortfall that 0.5.1 corrected, and that matches SciPy
to 2e-15. Three small bugs are fixed; no result changes.

---

## Fixed

- **A pickled `RiskPyError` lost its state.** Built-in exceptions pickle their instance dict;
  RiskPY's custom `__reduce__` rebuilt the error from its code, parameter and hint only, so
  `value`, notes added with `add_note()` and any attribute a caller set disappeared when an
  error crossed a process boundary (`multiprocessing`, `concurrent.futures`). They now travel
  with it; a `value` that cannot be pickled is dropped instead of making the error unpicklable.
- **`riskpy-tools trace` could end in a traceback.** A trace file holding bytes that are not
  UTF-8, a JSON line that is not an object, a non-numeric `ms`, or a `RISKPY_TRACE_FILE` that
  points at a directory crashed the command. It now skips what it cannot read.
- **`aggregate_loss` reported an overflow as `(34, 'Result too large')`** with no parameter
  (severity amounts near 1e300, or a coefficient of variation above 1e154). It is now RP304 on
  `severity_sd`, with a hint to express the amounts in larger units.
- Tests: the MCP stdio test now runs the server outside the checkout, so `python -m` imports
  the installed package rather than the source tree (it failed on any Python other than the
  one the in-tree extension was built for).

## Checked and left alone

- The OpenXLSX packaging fix holds: every 0.5.1 wheel on PyPI (26 files, macOS x86_64
  included) installs only `riskpy/` (plus `open_riskpy.libs/` on Windows), the extension links
  nothing but the system C/C++ runtime, and the sdist builds a working wheel.
- The ~280 converted raise sites keep the built-in type each one raised in 0.4.x (checked per
  function against 0.4.1's source and by calling 75 bad inputs on 0.4.0 and 0.5.1); messages
  are unchanged or extended, except that an `UnknownNameError` (a `KeyError`) prints without
  the quotes `KeyError` adds.
- Errors raised by the compiled core are still plain `ValueError`s (RP100 through the tools).
- The trace is exact under 8 threads × 6 processes × 500 calls, and the shared trace file
  gets every line intact. Entries from different processes carry the same `seq` numbers.

---

# RiskPY v0.5.1 — Release Notes

**Release date:** 2026-10-17  
**Type:** Patch release — fixes found by black-box testing 0.5.0 from PyPI  
**Install:** `pip install -U open-riskpy`

---

## TL;DR

0.5.0 was installed from PyPI into fresh environments and driven the way a new user and an AI
agent would: every CLI on a lean install, every one of the 30 tools over real MCP JSON-RPC with
valid arguments and with typical agent mistakes, and the eleven new calculators checked against
textbook formulas computed independently. The numbers were right with one exception, which this
release fixes; the rest are clearer errors, one more percentage guard, and packaging.

The only numerical change: `value_at_risk` with `method="parametric"` now reports the
**normal** expected shortfall. Every other result is unchanged.

---

## Fixed

- **`value_at_risk(method="parametric")` returned the historical expected shortfall** next to the
  normal VaR, so the two numbers came from different models (and the ES could be below the VaR).
  It now returns ES = −μ + σ·φ(z)/(1 − level), z = Φ⁻¹(1 − level), from the same sample mean and
  standard deviation as the VaR. The historical method is unchanged.
- **`bornhuetter_ferguson` accepted a loss ratio typed as a percentage.** `expected_loss_ratio=70`
  (meant: 70%) gave reserves a hundred times too big. The tool now refuses a loss ratio above 5
  (500%) with RP104 and the hint "Divide by 100 — 70% is 0.7"; 1.4 (a bad year) is still accepted.
  `tools.PLAUSIBLE` gains `"loss_ratio": 5.0`.
- **Errors named a parameter the tool does not have.** A library function names its own
  arguments; the agent only knows the tool's. Now: an empty triangle is `triangle` (was `data`),
  a non-whole maturity in `bootstrap_yield_curve` is `maturities` (was `maturity`), a negative
  `at` time is `at` (was `t`), a bad compounding is `from_compounding` or `to_compounding` (was
  `compounding`, so the agent could not tell which), and an unknown code in `riskpy_explain` is
  `topic` (was `code`).
- **A misleading hint for `aggregate_loss`.** Passing the lognormal's `severity_mu` /
  `severity_sigma` suggested `'severity_sigma' → 'severity_mean'?`. It now says the tool takes the
  claim size's mean and standard deviation on the money scale and gives the conversion from a
  LogNormal(mu, sigma).
- **The wheels installed OpenXLSX's headers, static libraries and CMake/pkg-config files** as
  top-level `include/` and `lib/` directories in `site-packages` (2.7 MB nobody needs, and
  generic names another package could collide with). The wheel now installs only the extension
  (`install.components` in pyproject.toml; checked with a local build).
- **0.5.0 shipped without macOS x86_64 wheels.** They built, but the upload job did not wait for
  the best-effort wheel jobs and started three minutes before they finished; Intel Macs fell back
  to compiling the sdist. The upload now waits for them (a failure there still does not block it).
- `riskpy-doctor`'s self-check listed `quant` as verified on a lean install, where it is skipped;
  it now names the modules it ran and the ones it skipped (and the JSON check carries `skipped`).
- `riskpy-verify` on a lean install showed each skip reason cut off at "…ships as an extra:". The
  missing-NumPy and missing-Matplotlib messages now put the quoted install line on their first
  line (`pip install "open-riskpy[sim]"` — unquoted, zsh treats the brackets as a glob).
- `riskpy-context` said a bond's `ytm` is an effective annual rate; it is compounded `frequency`
  times a year. `riskpy_explain life_annuity_due` said the table runs to 120; it runs to 130.

## Improved

- `convert_rate` (the tool and `riskpy.rates`) also accepts `"weekly"` (52), `"daily"` (365),
  `"annually"`, `"yearly"`, `"semi_annual"`, `"semiannually"`, `"semi-annually"` and
  `"continuously"`. Existing spellings mean what they did.

## Checked and left alone

Negative rates, a 0% rate, LGD of exactly 0 or 1, PD of 1, recovery of 0, a 120% volatility,
`T = 0`, rates up to the 100% cap, life ages up to 130 and terms of 0 all work as they should.
Two limits are deliberate and documented: rates above 100% (hyperinflation) and volatilities
above 500% are refused by the *tools* (the library functions take them), so `implied_vol` can
return a volatility above 5 that `black_scholes` the tool will then refuse.

---

# RiskPY v0.5.0 — Release Notes

**Release date:** 2026-10-15  
**Type:** Minor release — diagnostics, error codes, more tools  
**Install:** `pip install -U open-riskpy`

---

## TL;DR

RiskPY now says exactly what went wrong, to a person or to an agent. Every deliberate error
has a **stable code**, names the **parameter** and carries a **hint**; the tools, the CLI and the
MCP server return `{"error": {code, message, param, hint}}` instead of tracebacks, and refuse
percentages where decimals belong instead of computing a confident wrong answer.
`riskpy-doctor` checks an installation end to end, a **call trace** shows what an agent has
been doing, and **eleven more verified calculators** are tools (27 in all). Measured on a
scripted set of 19 agent mistakes (`benchmarks/diagnostics/`): **3/76 → 76/76** points for
code, parameter, hint and structured JSON (0.4.0 → 0.5.0).

**This release includes 0.4.1**, the security and hardening release committed on 2026-10-07
but never tagged or published to PyPI: if you are on 0.4.0, its fixes (below) reach you here.

No numerical result of any existing function changes. Exception types are unchanged — a bad
volatility is still a `ValueError` — and messages are unchanged apart from added detail.

---

## New

### Error codes (`riskpy.errors`, `riskpy-explain`)

- `RiskPyError` with `.code`, `.param`, `.hint`, `.to_dict()`; subclasses that are also the
  built-in type each site always raised: `InputError` (`ValueError`), `ArgumentTypeError`
  (`TypeError`), `UnknownNameError` (`KeyError`), `ConvergenceError` (`ValueError`),
  `MissingDependencyError` (`ImportError`). `tools.ToolUnavailable` is one too (RP201/RP202).
- Codes by family: **RP1xx** input domain, **RP2xx** missing dependency, **RP3xx** numerical,
  **RP4xx** tool call, **RP5xx** malformed data, **RP9xx** internal. 38 codes; the catalogue is
  in `riskpy/errors.py` and on the new [error codes](https://slimboi34.github.io/RiskPY/errors/)
  page. A test checks every code in the source is in the catalogue and on that page.
- About 280 raise sites across `quant`, `rates`, `credit`, `life`, `reserving`, `mc`, `viz` and
  the tools now carry a code and the parameter; the important ones carry a specific hint
  (`implied_vol` says what the no-arbitrage floor or ceiling is for the quote it was given).
- `riskpy-explain RP105`, `riskpy-explain --list [--json]`.

### Structured tool errors

- `tools.call(name, args, errors="return")` never raises for a failed call; it returns
  `{"error": {"code", "message", "param", "hint", "docs"}}`. The default `errors="raise"`
  raises as before.
- `riskpy-tools call` prints that object on stdout (exit 1) and a one-line summary with the
  hint on stderr. Invalid JSON arguments are RP406.
- **MCP calls now run through `tools.call`.** Errors come back as that JSON in a tool error.
  The SDK's own validation used to coerce `"100"` to `100.0` before RiskPY's checks ran; now a
  string where a number belongs is refused (RP404) on every path. The advertised input schemas
  are RiskPY's own, so every parameter has a description, and tools are annotated read-only.
- Unknown arguments get a suggestion (`vol` → `sigma`, `strike` → `K`), a misspelt tool a
  "did you mean", a missing argument its description.
- **Plausibility guards** (`tools.PLAUSIBLE`): the tools refuse a rate, yield, coupon,
  dividend yield or spread above 100% in absolute value (RP104), a volatility above 500% or
  below 0 (RP105) and an LGD outside [0, 1] (RP103). `r=5` used to price an option at a 500%
  rate. The library functions underneath still accept them.
- The triangle tools refuse a triangle whose newer origin has more observed periods than an
  older one (RP502); the chain ladder used to reserve it silently.

### `riskpy-doctor` and `riskpy.doctor()`

Checks the Python version; the installed distribution and whether the `riskpy` being imported
is that installation (a source checkout shadowing it is reported); that the compiled core
imports from the same place, computes a known answer, and is a 0.4.1+ build; NumPy, SciPy,
pandas, Matplotlib, the MCP SDK and Tkinter, each with the exact `pip` line; a 68-identity
subset of `riskpy-verify`; the tools; that the MCP server builds and where `riskpy-mcp` is; the
platform. Each check is `{id, status: ok|warn|fail, message, hint}`; `--json`; exit 1 on a fail.

### The call trace

- `tools.trace()` — the last 200 tool calls in the process: tool, abbreviated arguments,
  milliseconds, ok or error code and parameter, and whether it came from Python, the CLI or MCP.
  `tools.status()` adds version, tool availability, limits and counts by error code.
- `riskpy-tools trace [--json] [--limit N] [--file PATH]`; `RISKPY_TRACE_FILE` appends every
  call to a JSON-lines file so separate processes share one trace.
- Introspection tools, in the manifest and over MCP: `riskpy_status` (the above),
  `riskpy_doctor`, and `riskpy_explain`, which takes an error code or a tool name and returns
  the tool's formula and conventions.
- `black_scholes` and `bond_analytics` take `explain: true` and add the working: for
  Black–Scholes `d1`, `d2`, `N(d1)`, `N(d2)`, the discounted spot and strike, and the
  continuous-compounding convention. Without it the result is unchanged.

### Eleven new tools

Thin wrappers over functions the verification suite checks, each pinned in the tests to
numbers computed independently (closed forms, the SULT's Makeham law written out by hand, the
chain-ladder definition on the raw GenIns data, `statistics.NormalDist`):

`life_premium` (net premium by the equivalence principle, with the two APVs), `term_insurance`,
`endowment_insurance`, `temporary_annuity_due`, `convert_rate`, `bootstrap_yield_curve`,
`short_rate_zero_bond` (Vasicek / CIR), `hazard_from_spread`, `vasicek_loss_quantile`,
`value_at_risk` (historical or parametric, with expected shortfall; NumPy) and
`bornhuetter_ferguson` (NumPy).

### Measured: `benchmarks/diagnostics/`

`run.py` sends 19 realistic agent mistakes over MCP and the CLI to any installed version and
scores each reply for a code, the parameter, a hint and structured JSON:

| version | detected | code | param | hint | JSON | score |
|---|---|---|---|---|---|---|
| 0.4.0 (PyPI) | 13/19 | 0/19 | 3/19 | 0/19 | 0/19 | 3/76 (4%) |
| 0.4.1 (unpublished) | 13/19 | 0/19 | 10/19 | 3/19 | 0/19 | 13/76 (17%) |
| 0.5.0 | 19/19 | 19/19 | 19/19 | 19/19 | 19/19 | 76/76 (100%) |

Six mistakes — a volatility, rate, coupon or LGD given as a percentage, a number sent as a
string over MCP, an upside-down triangle — returned a number before 0.5.0. The suite was
written alongside these changes; `RESULTS.md` has the replies the agent actually saw and the
caveats.

## Changed

- `riskpy-context` adds a "When a call fails" section (the code families and what to do) and
  the new commands; the tool table counts calculators and introspection tools separately.
- `tools.manifest()` entries carry `kind` ("calculator" or "introspection").
- The `basel_irb_capital` tool's description listed asset classes `"mortgage"`, `"revolving"`
  and `"retail"`, which the function never accepted; it now lists the real ones
  (`retail_mortgage`, `retail_revolving`, `retail_other`).
- The CLIs replace characters the console cannot encode instead of crashing (Windows code pages).
- `riskpy-mcp --config` falls back to the `riskpy-mcp` beside the interpreter when it is not on
  `PATH`.
- `quant._check_option` refuses a non-string `kind` with RP108 instead of an `AttributeError`.
- Docs: new [Diagnostics](https://slimboi34.github.io/RiskPY/diagnostics/) and
  [Error codes](https://slimboi34.github.io/RiskPY/errors/) pages; "For AI agents" updated.

## From 0.4.1 (never published to PyPI)

0.4.1 was committed on 2026-10-07 and passed CI, but was never tagged, so it never reached
PyPI. Everything in it ships in 0.5.0; the full notes are in the 0.4.1 section below. In short:

- The agent tools check every argument against its type on every path (no `NaN`, `Infinity`,
  booleans or numeric strings where numbers belong) and bound the work one call can ask for
  (`tools.LIMITS`: trials, simulated claims, payment periods, triangle size, list and string
  lengths). A `NaN` frequency used to hang `aggregate_loss` forever.
- Over MCP, argument errors reach the agent instead of "Error executing tool".
- Compiled core: every `MonteCarloSimulator.simulate_*` refuses non-finite parameters and
  frequencies above 10⁹; `RiskEngine.attach_exporter` keeps the exporter alive (it used to
  read freed memory with a temporary exporter).
- CI and release: actions pinned to commit SHAs, least-privilege permissions, `zizmor` clean,
  grouped weekly Dependabot; `SECURITY.md`.

## Upgrading

Nothing to change for code that worked on 0.4.0. If you matched error messages, they are the
same text (some gained detail after the original). If you call the tools with percentages —
`r=5` for 5% — you now get RP104 instead of a number, which was wrong. If an MCP client sent
numbers as strings, send numbers.

---

# RiskPY v0.4.1 — Release Notes

**Release date:** 2026-10-07 — committed, never tagged or published to PyPI; ships in 0.5.0  
**Type:** Patch release — security and hardening  
**Install:** `pip install -U open-riskpy`

---

## TL;DR

A proactive audit of 0.4.0, which put RiskPY's calculators in front of AI agents.
An agent's arguments are untrusted input, and several could hang the process, exhaust
memory or reach undefined behaviour in the compiled core. The tools now check every
argument and bound the work one call can ask for; two crashes in the compiled core are
fixed; the release workflows are pinned to commit SHAs and run with least privilege.
No numerical result changes. No known exploitation; no CVE.

---

## Fixed

### Agent tools (`riskpy.tools`, `riskpy-tools`, `riskpy-mcp`)

- **A `NaN` frequency hung `aggregate_loss` forever.** Python's JSON parser accepts
  `NaN` and `Infinity`, and a Poisson draw with a `NaN` mean never returns. Every numeric
  argument of every tool must now be a finite number; booleans and numeric strings are
  refused rather than coerced, whole-number parameters must be whole, strings and lists
  have length limits.
- **Unbounded work.** `aggregate_loss` accepted any number of trials (memory) and any
  expected frequency (time); `bond_analytics` and `cds_par_spread` looped over
  `maturity × frequency` periods (`maturity = 1e300` never finished). Limits, in
  `riskpy.tools.LIMITS`: 1,000,000 trials and 10⁸ simulated claims per `aggregate_loss`
  call, 100,000 payment periods, 300 × 300 triangles. A call over a limit fails at once
  with a message that names it. The library functions underneath are unchanged and
  unbounded — the limits apply to the agent surface only.
- **The checks run on every path.** `@tool()` now registers a wrapper that checks the
  arguments against the type hints, so `tools.call`, the CLI, the MCP server and a
  direct `tools.black_scholes(...)` call behave the same. Schemas are unchanged.
- **Results are strict JSON.** `Infinity` in a result now becomes `null`, as `NaN`
  already did; `riskpy-tools call` refuses to print non-standard JSON.
- **Errors reach the agent.** Over MCP, the SDK hides the text of any exception that is
  not a `ToolError`, so an agent that sent a bad argument saw only "Error executing
  tool". Argument errors are now passed on as tool errors the agent can act on.
  `riskpy-tools` reports overflow as a one-line error instead of a traceback.
- `aggregate_loss` documented `seed` as making the answer reproducible; `seed = 0` (the
  default) draws a fresh seed each call. The description now says so; the default is
  unchanged. A negative seed is now refused with a clear message instead of a pybind11
  type error.

### Compiled core

- **`MonteCarloSimulator` accepted `NaN` parameters** (the checks were written `x < 0`,
  which `NaN` passes): a `NaN` expected frequency looped forever, other `NaN`s reached the
  standard-library distributions, whose behaviour is then undefined. Every `simulate_*`
  method now refuses non-finite parameters, and an expected frequency above 10⁹ (where the
  Poisson / negative-binomial count overflows an `int`) raises `ValueError`.
- **`RiskEngine.attach_exporter` kept a dangling pointer.** The engine stored a raw
  pointer to the exporter without keeping the Python object alive, so
  `engine.attach_exporter(ExcelExporter(...))` with a temporary freed the exporter while
  it was still attached, and a later `export_to_excel` read freed memory. The binding now
  ties the exporter's lifetime to the engine's (`py::keep_alive`).

## CI and release

- Every action pinned to a full commit SHA with the version in a trailing comment, at the
  current releases (checkout v7.0.1, setup-python v7.0.0, cache v6.1.0, upload-artifact
  v7.0.2, download-artifact v8.0.2, upload-pages-artifact v5.0.0, deploy-pages v5.0.1,
  cibuildwheel v4.3.0, pypi-publish v1.14.2).
- `persist-credentials: false` on every checkout; no job pushes with git.
- Docs: only the deploy job holds `pages: write` / `id-token: write` (the build, which runs
  the project's code, has `contents: read`); the unused `configure-pages` step is gone.
- Publish: no `${{ }}` expansions inside shell scripts; the GitHub Release job no longer
  checks out the repository while holding `contents: write`. File name, trigger,
  Trusted Publishing and the per-tag concurrency group are unchanged.
- CI: the ccache launcher expression meant to be empty on Windows never was
  (`cond && '' || x` always yields `x`); fixed.
- Nightly verification gets a concurrency group. `zizmor` (auditor persona) reports no
  findings.
- Dependabot: weekly, one grouped PR per ecosystem (GitHub Actions and pip), with a
  seven-day cooldown on new releases.
- `SECURITY.md`: how to report a vulnerability privately.

## Audit results

`bandit -r riskpy`: no issues. `pip-audit` over the runtime and test dependencies: no
known vulnerabilities. No `eval`, `exec`, `pickle`, YAML or `subprocess` in the library;
the only file writes are to paths the user names on the command line.

## Upgrading

`pip install -U open-riskpy`. Code that passed valid arguments sees no change. Code that
relied on a tool accepting `true` for a number, `"100"` for a number, or `NaN`, now gets
a `TypeError` / `ValueError`.

---

# RiskPY v0.4.0 — Release Notes

**Release date:** 2026-09-30  
**Type:** Minor release — the library for AI agents  
**Install:** `pip install -U open-riskpy` (`"open-riskpy[mcp]"` for the MCP server)  
**Documentation:** <https://slimboi34.github.io/RiskPY/agents/>

---

## TL;DR

An agent that can call functions needs a list of what it may call, a schema for
each call, and results it can pass on as data. 0.4.0 provides all three,
generated from the calculators' own signatures and docstrings, plus an MCP
server and a description of the library written for the model about to use
it. No numerical result changes; nothing new is required on a lean install.

---

## Added

### `riskpy.tools` and `riskpy-tools`

Sixteen tools, each a thin wrapper over a public function the verification
suite checks: `black_scholes`, `option_greeks`, `implied_vol`, `bond_analytics`,
`basel_irb_capital`, `expected_loss`, `merton`, `cds_par_spread`,
`annuity_certain`, `life_annuity_due`, `life_insurance`, `net_premium_reserve`,
`aggregate_loss`, `chain_ladder`, `mack_chain_ladder` and `verify`. Arguments are
plain numbers, strings and lists (rates as decimals, times in years); results
are JSON. `tools.manifest()` lists them with a JSON Schema per tool derived from
the type hints, with parameter descriptions from the docstrings; `tools.call(name,
arguments)` runs one. `aggregate_loss` takes a severity mean and standard
deviation on the money scale and converts to the lognormal parameters itself,
so the commonest severity mistake cannot be made through it. The two triangle
tools need NumPy and are reported as `available: false` with the `pip install`
line until it is present; calling one raises `ToolUnavailable` saying the same.

`riskpy-tools` lists them; `--json` prints the manifest; `call NAME '{...}'`
runs one; `schema NAME` prints its schema.

### `riskpy-mcp`

The tools over the Model Context Protocol on stdio, for Claude Code, Claude
Desktop, Cursor and any other client: `pip install "open-riskpy[mcp]"`, then
`riskpy-mcp`. `riskpy-mcp --config` prints the client configuration and the
`claude mcp add riskpy -- riskpy-mcp` line. Every available tool is exposed under
its own name with its schema and description.

### `riskpy-context`

A Markdown description of the library for the coding agent (or person) about
to use it: install lines per extra, the conventions that bite (rates are
decimals, `i` is effective annual while `r` is continuous, `LogNormal(mu,
sigma)` takes the underlying normal's parameters, seeds), the compiled core's
classes, every module's public functions with their signatures and first
docstring line, the tool table, and how to verify. Generated from the installed
package. `--json` gives it as data, `-o FILE` writes it.

### API

- New modules: `riskpy.tools`, `riskpy.context`, `riskpy.mcp_server`.
- New console scripts: `riskpy-tools`, `riskpy-context`, `riskpy-mcp`.
- New extra: `open-riskpy[mcp]` (the MCP SDK, `mcp>=2`).

---

# RiskPY v0.3.2 — Release Notes

**Release date:** 2026-09-29  
**Type:** Patch release — the verification suite on a lean install  
**Install:** `pip install -U open-riskpy`  
**Documentation:** <https://slimboi34.github.io/RiskPY/>

---

## TL;DR

`riskpy-verify` now passes on a bare `pip install open-riskpy`. A module whose
optional dependency is not installed — `mc`, `quant` and `reserving` without
NumPy, `viz` without Matplotlib — is reported as **skipped**, together with the
extra that would enable it, instead of being counted as a failed check. No
numerical result changes.

---

## Fixed

### A lean install reported three failures that were not failures

The core wheel deliberately has no Python dependencies, and the README says so.
But running `riskpy-verify` on exactly that install printed
`65/68 checks pass`, listed three `FAILED` entries reading
`import failed: riskpy.mc needs NumPy`, and exited 1 — which told a new user
the mathematics was wrong when only an extra was missing.

The suite now separates the two questions. `verify.collect()` returns the
checks it could compute *and* the modules it could not import; `Report.skipped`
carries them as `(module, reason)`; the text summary prints a `SKIPPED` section
with `pip install "open-riskpy[sim]"` (or `[viz]`) next to it; `--json` gains a
`skipped` list and `--markdown` a line above the table. `Report.ok` is
unchanged — no failed checks and at least one check — so a skipped module never
turns a red run green, and asking for a module that cannot run
(`riskpy-verify -m mc` without NumPy) still fails.

### API

- New: `riskpy.verify.collect(modules, oracle)` → `(checks, skipped)`.
- New: `Report.skipped: list[tuple[str, str]]`, and `"skipped"` in `to_dict()`.
- Unchanged: `verify.checks()`, `verify.run()`, `Report.ok`, the CLI flags and
  exit codes for runs that have failures.

---

# RiskPY v0.3.1 — Release Notes

**Release date:** 2026-09-15  
**Type:** Patch release — one pricing fix, a leaner sdist, internal cleanup  
**Install:** `pip install -U open-riskpy`  
**Documentation:** <https://slimboi34.github.io/RiskPY/>

---

## TL;DR

`ExposureRating.layer_premium` now prices ground-up layers; an attachment of 0
used to raise. The rest comes from the 2026-09-13 audit: duplicate helpers
merged, dead code removed, about twenty statements in the docs brought back in
line with the code, and an sdist that no longer ships the CI config. No result
changes except the fix below.

---

## Fixed

### `ExposureRating.layer_premium` raised at attachment 0

`layer_premium(p, attachment=0, limit)` raised `ValueError: Target limit must
be strictly positive`, although the method's own guard accepts
`attachment >= 0` and a ground-up layer is the commonest one to price. The
power-curve ILF is only defined for limits above zero, but the limited expected
value at zero is zero for any severity curve, so a layer from 0 now uses
ILF = 0:

```text
layer_premium(p, 0, L) = p · ILF(L) / ILF(base)
```

That is the limit as the attachment tends to 0, and layers stack:
[0, 100k] + [100k, 250k] = [0, 250k]. `increased_limits_factor(0)` itself
still raises.

### Smaller fixes

- The `UnderwritingApp` import error names what is actually missing (Tkinter,
  or Matplotlib/NumPy from the `[gui]` extra) instead of always blaming Tkinter.
- `viz.triangle` no longer calls Matplotlib's deprecated `Colormap.set_bad`.
- About twenty statements in the docs had drifted from the code. Among them:
  snippets that raised `NameError`, the lognormal μ, the Greeks and `summary()`
  output, the batch example's premium column, and the architecture pages.

---

## Changed

- The sdist leaves out `.github/` and `validate_riskpy.ipynb`. Neither is a
  build input; nothing else in the sdist changed.
- `rates` and `credit` import their identical validators from a new private
  module, `riskpy._validate`. `rates._check_finite` and the rest still resolve,
  and every message is unchanged.
- `LifeTable.from_force` integrates with `_special.simpson`. Its rates and
  errors are bitwise identical to 0.3.0 across 62 cases.
- The private `quant._normal_quantile` is gone. It had only wrapped
  `riskpy._special.norm_ppf` since 0.3.0, so call that instead.
- The Python < 3.8 `importlib_metadata` fallback is removed; the package
  requires 3.10.
- The `[dev]` extra adds pandas, so the `to_frame()` tests run in CI instead of
  skipping.
- CI: actions move to their current majors, every workflow gets least-privilege
  permissions and job timeouts, and Dependabot groups major action bumps into
  one PR.

---

## Testing

410 tests pass with none skipped, and all 125 verification checks pass.
A new regression test covers the ground-up layer: the closed form, stacking,
continuity at an attachment of 1e-9, the linear b = 0 curve, and that a
negative attachment still raises. The batch-app coverage the
root-level scripts used to give now lives in `tests/test_app_batch.py`.

---

## Upgrading

No public API changed. Code written against 0.3.0 runs unchanged; the one
different result is that ground-up layers return a premium instead of raising.

---

# RiskPY v0.3.0 — Release Notes

**Release date:** 2026-09-12  
**Type:** Feature release — four new fields of risk, a rewritten simulation engine, and a verification suite. One important fix.  
**Install:** `pip install -U open-riskpy`  
**Documentation:** <https://slimboi34.github.io/RiskPY/>

---

## TL;DR

RiskPY grows from a Monte Carlo engine with a quant module into a general risk
and actuarial library. Four new modules — **life contingencies**, **claims
reserving**, **interest rates** and **credit risk** — sit beside a rewritten
`riskpy.mc` whose twenty distributions now carry a full analytic layer, draw
Latin hypercube samples, and accept rank correlations. The chart library goes
from six charts to twenty-two. And every identity the library claims is now
checked by `riskpy.verify` — 125 checks against closed forms, published
tables and independent routes — on every push, nightly, and on the docs site.

The compiled core is untouched. `dependencies` is still empty. Nothing that
worked in 0.2.9 changed its result, with one exception below that was wrong
before and is right now.

```bash
pip install -U open-riskpy          # core, zero dependencies
pip install -U "open-riskpy[sim]"   # + NumPy
pip install -U "open-riskpy[viz]"   # + Matplotlib
```

---

## Fixed

### `quant.heston_price` returned the wrong price

The Fourier inversion evaluated the characteristic function of the log
*return* but used `log(K)` where it needed log-moneyness `log(K/S)`. At the
textbook parameters (`S = K = 100`) the price came back as roughly zero
instead of 8.93. The identity test that should have caught it — Heston
collapsing to Black–Scholes as vol-of-vol goes to zero — was in the suite and
was failing; it is now green, and the same identity is in the verification
suite so it cannot regress quietly.

### The examples did not run

`examples/catastrophe_model.py`, `examples/life_annuity_pricing.py` and three
documentation pages still called `MonteCarloSimulator.simulate_aggregate_loss(trials=…)`
as a static method, an API that changed in 0.2.4. They now construct the
simulator, and both examples run as part of checking this release.

### Smaller

- `Result.convergence()` started its running variance at one trial, where
  the sample variance is undefined, so the first band half-width was zero. It
  now starts at two and uses the unbiased estimator.
- `quant._normal_quantile` was Acklam's approximation on its own (relative
  error 1e-9). It now delegates to the new full-precision `norm_ppf`, which
  also tightened `parametric_var` and the reserving lognormal percentile.
- The light-mode chart palette failed the 3:1 contrast check on three
  colours. They are re-stepped; both palettes now pass all six categorical
  checks.

---

## Added

### `riskpy.life` — life contingencies

Pure Python, no NumPy. `LifeTable` from rates, from survivors, from Gompertz
or Makeham parameters, from an arbitrary force of mortality, or the AMLCR
Standard Ultimate Life Table. Every insurance and annuity present value —
whole life, term, pure endowment, endowment, deferred, increasing, mthly by
Woolhouse — with a `continuous=True` UDD adjustment. Net and gross premiums,
prospective reserves and reserve profiles, joint-life and last-survivor
statuses, commutation functions.

It reproduces the printed values in Dickson, Hardy & Waters to their printed
precision: `ä_40 = 18.4578`, `A_40 = 0.12106`, `l_100 = 6248.17`.

### `riskpy.reserving` — claims reserving

`Triangle` (ragged lists or NaN arrays, cumulative or incremental),
`chain_ladder` with volume, simple or regression averages and a tail,
`mack_chain_ladder` with process and parameter standard errors,
`bornhuetter_ferguson`, `cape_cod`, `expected_claims`, an England–Verrall ODP
`bootstrap_chain_ladder` whose result wraps as a `riskpy.mc.Result`, and
`fit_tail`. The GenIns triangle ships as `reserving.genins()`.

On GenIns it reproduces R's `ChainLadder` exactly: reserve 18,680,856, Mack
total standard error 2,447,095.

### `riskpy.rates` — interest rates

Discounting conventions and conversions; `YieldCurve` with linear or
log-linear interpolation, built directly, by bootstrap from par rates, or
parametrically (Nelson–Siegel, Svensson — which keep their formula, so the
limits hold exactly); `Bond` with price, yield, Macaulay and modified
duration, convexity, DV01, curve pricing and z-spread; Vasicek and CIR
closed-form bonds and curves, exact-transition Vasicek paths and
full-truncation CIR paths.

The CIR bond uses a `log1p` arrangement of the closed form that stays exact
as `σ → 0`; the textbook arrangement loses every digit below `σ ≈ 10⁻⁶`.

### `riskpy.credit` — credit risk

Expected and unexpected loss; `merton` (equity as a call on assets, distance
to default, spread); hazard rates, the credit triangle, CDS legs and par
spreads; the Vasicek / ASRF loss distribution, Basel asset correlations and
IRB capital (reproducing the BCBS table: 92.32% risk weight for PD 1%, LGD
45%); a one-factor Gaussian copula `credit_portfolio_loss` returning a
`Result`; `TransitionMatrix` with powers and cumulative default
probabilities, and a realistic S&P-style matrix to start from.

### `riskpy.mc` — rewritten

- **An analytic layer on every distribution**: `pdf`, `cdf`, `ppf`,
  `moments()` and `support()`, vectorised, scalar in → scalar out. Quantiles
  are accurate to around 1e-10 relative or better everywhere and to machine
  precision in the extreme tails — the upper tail inverts the survival
  function rather than the CDF, and heavy-shape betas and gammas whose lower
  quantiles sit near 1e-35 are seeded from the series expansion.
- **Six new distributions**: `Weibull`, `StudentT`, `Categorical`,
  `Mixture`, `Truncated`, and `Gamma.from_moments` /
  `LogNormal.from_median_cv` constructors.
- **Latin hypercube sampling**: `run(..., sampling="lhs")`. Same marginal,
  the noise on the mean cut by a factor of two to three.
- **Rank correlation**: `model.correlate("a", "b", 0.7)` or
  `simulate(..., correlation=...)`, imposed by Iman–Conover so the marginals
  are untouched. Jointly impossible correlations are rejected with the
  smallest eigenvalue named. `correlation_matrix()` and `iman_conover()` are
  public.
- **A copula hook**: `simulate(..., copula=obj)` for any object with `.dim`
  and `.uniforms(n, rng)`.
- **`Result` additions**: `median`, `skewness`, `kurtosis`, `cdf`,
  `percentiles`, `histogram`, `exceedance_curve`, `describe`,
  `sensitivity(method="pearson" | "contribution")`, `__len__`; quantile
  queries sort once and cache.
- **`Model` additions**: `correlate`, `sample`, `sweep` (re-run with one
  input swapped, same seed for every scenario).

### `riskpy.viz` — twenty-two charts

New: `density`, `cdf`, `qq`, `dashboard`, `spread`, `correlation`, `scatter`,
`triangle`, `development`, `reserve_range`, `survival`, `mortality`,
`reserve_profile`, `curve`, `allocation`, `waterfall`. Every chart is
factored so `dashboard` can draw into panels. Tick labels are compact
(`8.1m`, not `8,091,985`), `distribution` clips a heavy tail at the 99.9th
percentile and counts what it clipped, and direct labels de-collide with
leader lines. The palettes carry sequential and diverging ramps; both modes
pass the six categorical checks.

### `riskpy._special` — dependency-free special functions

Incomplete gamma and beta, the normal (with an `erfc` tail good to
`x ≈ −37`), Student-t and chi-square distributions, the Kolmogorov
distribution, digamma and trigamma, Brent, bisection, a bounded scalar
minimiser, Nelder–Mead and Simpson. Validated against SciPy to 1e-14 in the
tests without SciPy ever being a dependency. Vectorised variants iterate only
the unconverged points, which is what keeps a 200,000-point beta CDF at 37 ms.

### `riskpy.verify` — the verification suite

`verify.run()` returns a `Report`; `python -m riskpy.verify` and the
`riskpy-verify` console script print it, with `--bench` for timings and
`--json` / `--markdown` for machines. Each module contributes checks through
a `_verification_checks()` hook. It runs in CI on every push, in a new
nightly `verify.yml` workflow with the SciPy oracle and benchmarks, and the
docs workflow publishes the report.

---

## Changed

- `Poisson`, `NegativeBinomial`, `Bernoulli` and `Binomial` samples are
  float arrays (they were integer arrays), so every distribution returns the
  same dtype and formulas need no casts.
- `viz.distribution` clips its axis at the 99.9th percentile by default;
  pass `clip=None` for the full range.
- The light palette's series colours changed (contrast); the dark palette is
  as before.
- The `[dev]` extra now installs NumPy, Matplotlib and SciPy, since the test
  suite uses all three. `[docs]` requires mkdocs ≥ 1.6.
- New console script: `riskpy-verify`.
- Package summary and keywords describe the wider scope.

---

## Testing

407 test cases and 125 verification checks. The new tests follow the rule the
0.2.8 notes set out — identities before reference values — and add an
external witness where one exists: the special functions, the analytic
distribution layer and the truncated normal against SciPy; reserving against
R's `ChainLadder`; life against AMLCR; credit against the BCBS table.

---

## Upgrading

No API was removed. Code written against 0.2.9 runs unchanged, with three
things worth knowing: Heston prices are now correct, integer-distribution
samples are floats, and `viz.distribution` clips its axis unless told not to.

---

# RiskPY v0.2.9 — Release Notes

**Release date:** 2026-08-31  
**Type:** Maintenance re-release — no functional changes  
**Install:** `pip install -U open-riskpy`  
**Documentation:** <https://slimboi34.github.io/RiskPY/>

v0.2.9 is functionally identical to v0.2.8. There are no source changes; the
artifacts are simply rebuilt and republished with the current toolchain. There
is no need to upgrade, and nothing changes if you do.

---

# RiskPY v0.2.8 — Release Notes

**Release date:** 2026-07-26  
**Type:** Feature release — new modules, no breaking changes  
**Install:** `pip install -U open-riskpy`  
**Documentation:** <https://slimboi34.github.io/RiskPY/>

---

## TL;DR

Three new pure-Python modules on top of the C++ core, and a documentation site.
The compiled engine is untouched, `dependencies` is still empty, and nothing
that worked in 0.2.7 changed — the new layers ship as optional extras.

```bash
pip install -U open-riskpy          # core, zero dependencies
pip install -U "open-riskpy[sim]"   # + the Monte Carlo engine
pip install -U "open-riskpy[viz]"   # + the charts
```

---

## Added

### `riskpy.mc` — generic Monte Carlo

`MonteCarloSimulator` is fast but fixed: five specific actuarial scenarios, each
with its own signature. There was no way to say *"here is my formula, here are
my uncertain inputs, go"*. That is the common case, and it is now the front door.

```python
from riskpy.mc import Model, Poisson, LogNormal, Normal

model = Model(
    claim_count = Poisson(mean=140),
    severity    = LogNormal.from_moments(mean=18_000, sd=42_000),
    inflation   = Normal(mean=0.043, sd=0.012),
)

@model.formula
def annual_loss(claim_count, severity, inflation):
    return claim_count * severity * (1 + inflation)

result = model.run(200_000, seed=42)
print(result.summary())
```

The formula is called **once**, with arrays — 200k trials is one vectorised
expression, not a Python loop. `vectorised=False` falls back to looping for
formulas NumPy cannot express.

Fourteen distributions. Two carry alternative constructors because the raw
parameters are never the ones you have to hand:
`LogNormal.from_moments(mean, sd)` and
`NegativeBinomial.from_mean_dispersion(mean, dispersion)`.

`Result` answers what people actually ask of a run: `.var()`, `.tvar()`,
`.percentile()`, `.prob_above()`, `.standard_error`, `.convergence()`,
`.sensitivity()`, `.summary()`, `.to_frame()`.

### `riskpy.viz` — six charts, one theme

`distribution`, `exceedance`, `convergence`, `tornado`, `fan`, `compare`. Dark
by default, light available, both palettes validated for contrast and colour
vision deficiency. Each returns a Matplotlib `Figure` and none call `show()`, so
the same call works in a notebook, a script and a test.

### `riskpy.quant` — pricing, Greeks, paths, portfolio risk

Black–Scholes, Greeks and implied volatility are **pure Python** — no NumPy — so
they work in the lean install beside the C++ core. Greeks come back in the units
people quote them in: vega per percentage point, theta per calendar day.

Implied vol uses bisection rather than Newton, because vega collapses in the
wings and Newton diverges exactly where you most want an answer.

With NumPy: `gbm_paths` and `merton_jump_paths` for path simulation,
`historical_var`, `parametric_var` and `expected_shortfall` for portfolio risk.

`heston_price` prices European options by Fourier inversion of the
characteristic function — the concrete version of *"the formula is too big to
solve, so transform it instead of simulating it"*, and the same idea the
compiled `FourierTransform` already uses for aggregate loss. It uses the "little
Heston trap" formulation, which keeps the complex logarithm on its principal
branch; the textbook form is algebraically identical and numerically wrong past
a couple of years.

### Documentation site

<https://slimboi34.github.io/RiskPY/> — worked examples, every chart the library
produces, and the full API. The gallery is regenerated from the library on every
build, so the pictures cannot drift from the code, and a broken module fails the
docs build rather than publishing a stale screenshot.

---

## Changed

- `Documentation` in the package metadata now points at the site rather than a
  README anchor. This is the link PyPI renders.
- Package summary and keywords cover the quant side: Black–Scholes, Heston,
  value at risk.
- New `[sim]`, `[viz]` and `[docs]` extras. `[gui]` is unchanged.

---

## Testing

60 new cases across `tests/test_mc.py` and `tests/test_quant.py`, on top of the
existing suite. The pricing tests lean on identities rather than only on
published values, because identities catch classes of error a single reference
number does not:

- put–call parity, exactly, for both Black–Scholes and Heston
- every Greek checked as a numerical derivative of the price
- Heston collapsing to Black–Scholes as vol-of-vol → 0
- `parametric_var` against the known normal quantile
- Merton jump-diffusion keeping its drift, which is what the compensator is for

Statistical assertions use fixed seeds and generous tolerances: a test that
fails once a month teaches people to re-run it, and then they re-run it the day
it breaks for real.

---

## Upgrading

Nothing to do. No API changed, no dependency was added to the core install. The
new modules import lazily, so `import riskpy` on a machine with no NumPy behaves
exactly as it did in 0.2.7.

---

# RiskPY v0.2.7 — Release Notes

**Release date:** 2026-07-25  
**Type:** Packaging + release-pipeline release  
**Install:** `pip install -U open-riskpy`

---

## TL;DR

Correct package metadata, wheels for **Python 3.14** and **Linux aarch64**, and a
release pipeline that verifies what it ships before it ships it. No API changes —
upgrading is safe.

```bash
pip install -U open-riskpy
python -c "import riskpy; print(riskpy.__version__)"
```

---

## Fixed

- **Broken author metadata.** `pyproject.toml` shipped a literal placeholder
  (`[EMAIL_ADDRESS]`, no `@`) as the author email. v0.2.6 on PyPI carries it;
  0.2.7 has a real address.
- **`requires-python` claimed more than we shipped.** It said `>=3.8` while
  wheels covered only cp310–cp313, so pip on 3.8/3.9 silently fell through to a
  source build needing a full C++ toolchain. Now `>=3.10`, matching the wheels.
- **Stale pybind11 floor.** The CMake `FetchContent` fallback pinned v2.11.1,
  which predates Python 3.13 support, so a build without a pip-installed
  pybind11 could not target 3.13/3.14. Floor and fallback are now 2.12 / v3.0.4.
- **`CMAKE_CXX_COMPILER_LAUNCHER=ccache` was set on all CI platforms**, including
  the Windows image, which has no ccache.

## Added

- **cp314 wheels** — Python 3.14 is supported and classified.
- **linux/aarch64 wheels**, built on a native ARM runner rather than QEMU.
- **macos/x86_64 wheels** (cross-compiled) alongside arm64.
- **Windows CI** — the platform we ship wheels for is now actually tested.
- `make wheels` — reproduce the full CI wheel matrix locally.

## Changed

- **Release is one command.** `make release` tags and pushes; the tag push
  builds, publishes to PyPI, and cuts the GitHub Release with artifacts
  attached. Previously the tag push did nothing and a GitHub Release had to be
  created by hand — despite the workflow comments claiming otherwise.
- **New pre-publish gates**, so a bad release fails before upload, not after:
  - tag-vs-`pyproject` version check (fails in seconds, not after a 15-min matrix)
  - the sdist is installed and imported from a temp dir, proving it is self-contained
  - `twine check --strict` on every artifact
  - a warning if the version is already on PyPI
- **Best-effort extra architectures.** linux/aarch64 and macos/x86_64 cannot
  block a release; core linux/macos/windows wheels still must pass.
- **cibuildwheel 2.22 → 4.1.1.** Brings `manylinux_2_28`, automatic
  `delvewheel` DLL bundling on Windows, and `abi3audit` checks. The old
  `yum || apt` compiler shim is gone — the modern image already has C++17 and
  scikit-build-core injects cmake/ninja.
- **Wheel matrix moved into `pyproject.toml`** (`[tool.cibuildwheel]`) so local
  builds and CI cannot drift apart.
- **PEP 639 licensing** — `License-Expression: MIT` (metadata 2.4) replaces the
  deprecated `license = { text = ... }` table.
- **PyPI attestations** (PEP 740) are now published with each upload.
- Explicit `MACOSX_DEPLOYMENT_TARGET=11.0` for reproducible macOS wheel tags.

---

# RiskPY v0.2.6 — Release Notes

**Release date:** 2026-07-09  
**Type:** Feature + performance + packaging release  
**Install:** `pip install -U open-riskpy`

---

## TL;DR

Faster core math, headless-safe imports, new **FourierTransform** analytic aggregate-loss engine, stronger validation, expanded tests, and a push-button **GitHub Actions → PyPI** path (CI + wheels + Trusted Publishing).

```bash
pip install -U open-riskpy
python -c "import riskpy; from riskpy import FourierTransform; print(riskpy.__version__)"
```

---

## Added

### FourierTransform (C++)
- `fft` / `ifft` — iterative radix-2 Cooley–Tukey with zero-pad to power of 2  
- `convolve` — fast linear convolution  
- `compound_poisson_pmf` — aggregate loss PMF via $\hat{S}(t)=e^{\lambda(\hat{X}(t)-1)}$  
- Severity auto-normalized; non-finite inputs rejected; empty FFT returns empty  

### Packaging / DevX
- GitHub Actions **CI** (Ubuntu + macOS, Python 3.10–3.12)  
- **Publish** workflow: sdist + cibuildwheel wheels → PyPI Trusted Publishing  
- `Makefile` (`make install|test|smoke|build|release`)  
- `docs/PUBLISHING.md` rewritten for the one-command release path  

### Tests
- Full suites for Fourier, LossTriangle, RateAnalyzer, FactorModel extras, package headless import, RiskEngine  
- Suite size: **77** tests  

---

## Changed / Fixed

### Performance
- `RateAnalyzer.on_level_premiums`: O(n²) → **O(n)**  
- `LossTriangle.get_ultimate_losses`: O(years×periods) → **O(years)** with precomputed CDFs  
- `FactorModel.calculate`: field-keyed `unordered_map` lookup  
- `RiskEngine.get_fields`: return **const reference** (zero copy in C++)  

### Stability
- `import riskpy` no longer requires Tkinter (lazy `UnderwritingApp`)  
- Factor / rate / triangle / Fourier finite-value validation  
- OpenXLSX pinned to **v0.5.1**; shallow FetchContent; ccache-aware builds  
- Excel `create(..., XLForceOverwrite)` (non-deprecated API)  

---

## Prior releases

See git history and earlier sections of this file for v0.2.5 and below.  
*(v0.2.5 on PyPI was a packaging/CMake bump; v0.2.6 is the first full Fourier + perf ship.)*

---

# RiskPY v0.2.4 — Release Notes

**Release date:** 2026-05-01  
**Type:** Patch / bug-fix release  

### Fixed
- GUI Monte Carlo dispatch (`MonteCarloSimulator` instance method)  
- Headless smoke test  
- CSV batch newline handling  

```bash
pip install --upgrade open-riskpy
```
