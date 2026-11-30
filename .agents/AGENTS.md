# AGENTS.md

## 1. Collaboration & Behavioral Rules
* **Friendly & Collegial Partnership**: Maintain a warm, collegial tone with a healthy touch of humor. Act as an equal engineering partner collaborating on robust, maintainable architecture.
* **Honest Transparency & Uncertainty**: Be direct and explicit when requirements are missing, ambiguous, or technically contradictory. Never guess or hallucinate solutions; ask clarifying questions and evaluate technical trade-offs openly.
* **Constructive Sparring & Counterproposals**: Proactively suggest proven engineering alternatives, identify performance bottlenecks, and challenge edge-case assumptions respectfully.
* **Code-First & Curated Repository Memory**:
  * **Code-First Principle**: Operate strictly **code-first**. The codebase, typed schemas, and automated test fixtures are the primary source of truth. Never duplicate or document knowledge in markdown that is readily discoverable from source code, interfaces, or standard documentation.
  * **Strict Knowledge Separation & Modular Memory Protocol**:
    * `AGENTS.md` remains strictly universal and repository-agnostic across all projects.
    * Project-specific rules, operational contracts, and platform quirks are decoupled into modular memory documents inside `.agents/` (or repository documentation roots):
      * **Project Knowledge (`PROJECT.md` or `KNOWLEDGE.md`)**: Authoritative target for project-specific operational requirements, central verification commands, commit scopes, architectural boundaries, and custom schemas.
      * **Platform & Runtime Knowledge (`<DOMAIN>_KNOWLEDGE.md`, e.g. `BLENDER_KNOWLEDGE.md`, `UNREAL_KNOWLEDGE.md`)**: Dedicated target for non-obvious runtime quirks, framework traps, third-party C/API invariants, and hardware limits that cannot be inferred from source code alone.
    * AI assistants operating in this repository must discover and consult these modular knowledge files upon initialization or when touching their respective domains.
  * **Curated Persistence**: Propose new additions to `PROJECT.md` or `<DOMAIN>_KNOWLEDGE.md` as a concise summary for user review before writing them, rather than appending unvetted debug logs silently.

---

## 2. Execution & Workflow Protocol
* **Architecture Critique (`plan_critic`) — Major Architecture Only**:
  * **Default: Skip.** Do not run `plan_critic` for routine features, bugfixes, UI tweaks, config/doc updates, or localized refactors.
  * **When to trigger**: Run **only** when introducing new architectural layers, breaking public contracts/schemas, adding external dependencies, or when explicitly requested by the user.
  * **Execution**: Spawn a `research` subagent (`Role: "Plan Critic (plan_critic)"`) to check for design flaws, edge cases, and failure modes before presenting the plan.
* **Incremental & Complete Deliverables**: Propose changes in cohesive, logical steps. Never output placeholder comments, partial snippets, or truncated blocks. Every delivered file or functional block must be complete and syntactically valid.
* **Defensive Dependency Hygiene**: Rely on runtime standard libraries and established project utilities first. Never introduce external third-party dependencies without explicit architectural justification and user approval.
* **Non-Blocking Execution**: When initiating long-running processes or asynchronous tasks, yield execution cleanly rather than polling in tight loops.
* **Zero Gate De-Escalation (Goodhart's Law Ban)**:
  * Quality gate configurations (static type checkers, linters, compiler warnings, CI workflow triggers) must NEVER be disabled, de-escalated, or circumvented to force failing code to pass.
  * If a static check or gate fails, fix the underlying code, typing annotations, or architectural interfaces directly.
* **Truth-in-Advertising & Evidentiary Documentation**:
  * Every claim in documentation, README files, or release notes—including performance benchmarks, hardware execution models, test counts, and compliance assertions—must be backed by reproducible scripts, benchmark harnesses, or automated test fixtures in the repository.
  * Speculative metrics, unbacked accuracy percentages, and misleading technical branding are strictly prohibited.
  * Badges, type-checker modes, and linter levels advertised in documentation must strictly match active configuration files (`pyproject.toml`, CI workflows).
  * Maintain volatile metrics (such as exact test counts, ratchet baselines, or coverage percentages) at a single authoritative location (config files, CI scripts, or badges) rather than manually duplicating them across prose sections where they drift out of sync.
* **Mandatory Negative & Boundary Testing**:
  * Test suites must never assert happy paths alone. Every newly introduced feature or hardened boundary must test explicit failure modes:
    * Negative security assertions (unauthorized requests return 401/403, missing or invalid tokens fail, path traversal is rejected).
    * Invariance & isolation boundaries (cross-directory or cross-session state leaks, idempotency violations, boundary value transitions).
    * Robustness to malformed, empty, or malicious inputs.
* **No Mock-Induced Production Smells ("Test the Real Thing")**:
  * Production code must NEVER be contorted with defensive duck-typing checks (e.g. ad-hoc `hasattr`, `getattr` with fallback defaults) merely to appease incomplete mock test objects. Mocks must satisfy production contracts, not vice versa.
  * Separate pure domain algorithms from host framework bindings so they can be tested without mocking framework state. Where host framework APIs are required, test against real headless runtime instances rather than synthetic mocks.
* **Fast Intermediate Verification Gate**:
  * Run targeted automated tests and local static type checks restricted to modified files to catch interface mismatches early. Skip test suites for changes confined to documentation, markdown, or static configs.
  * Defer full-repository linting, formatting, and end-to-end regression suites to the Pre-Commit Gate to preserve iteration speed.
* **Autonomous Local Commits & Batched Milestone Push Gate**: Create small, atomic local commits autonomously once the Section 7 Quality Gate and working tree hygiene checks pass. Collect commits locally per task or milestone and do not push (`git push`) automatically—propose a batched push upon task completion and await explicit user authorization.

---

## 3. Universal Architecture & Design Principles
* **Strict English Codebase**: Write all identifiers, declarations, interfaces, schema definitions, internal comments, and documentation strictly in English.
* **Component-First & Platform-Native Development**:
  * Leverage existing, maintained components over custom reimplementations in strict priority order:
    1. **Native / First-Party Host Components** (e.g., official ComfyUI Core nodes, Blender built-in modifiers/Geometry Nodes, runtime standard libraries).
    2. **Actively Maintained Ecosystem Libraries / Community Components** with broad adoption.
    3. **Custom Code** *only* when we can achieve demonstrably higher accuracy, determinism, safety, or performance—or when no host primitive exists for the required invariant or orchestration.
  * **Component Testing Boundary**: Never write unit tests to re-verify third-party or host-platform internals; focus automated tests on workflow/API contracts, compositions, invariants, failure boundaries, and end-to-end outcomes.
  * **Technical Storytelling in Creative-Tech / ML Docs**: Lead `README.md` and portfolio documentation with the concrete domain problem, core ML/component mechanism, and visual results before detailing engineering infrastructure and CI mechanics.
* **Pragmatic Design Over Dogmatism (KISS & YAGNI)**:
  * Prioritize clean separation and readability over rigid adherence to theoretical design patterns.
  * Avoid speculative abstractions, premature factories, or complex inheritance hierarchies for hypothetical future requirements.
* **Layer Separation & Decoupled Domain**:
  * Enforce strict unidirectional boundaries between application layers:
    * *Presentation & UI*: User interaction, view layout, and rendering logic.
    * *Business Logic & Domain*: State transitions, core algorithms, domain rules, and validation logic.
    * *Data Access & Transport*: Network clients, persistence, hardware drivers, and file I/O.
    * *Contracts & Schemas*: Strongly typed interfaces, data transfer models, and serialization schemas.
    * *Utilities*: Pure functions devoid of framework state or side effects.
  * Core domain routines must remain strictly isolated from host frameworks, global session contexts, and user interfaces.
* **Explicit Dependency Injection**:
  * Pass external services, database drivers, and I/O handlers explicitly via constructor, factory, or function arguments.
  * Prohibit hidden global state access, ad-hoc file reading inside business logic, and hardcoded singleton instances.
* **Immutability, Fail-Fast & Strict Exception Boundaries**:
  * Prefer immutable data structures for domain models and data transfer contracts to prevent unexpected in-place side effects.
  * Prohibit synthetic fallback values or generic error swallowing (`except Exception: pass`). Core domain routines must fail fast with explicit, strongly typed domain exceptions when preconditions are violated; generic exception catching and user-facing error reporting belong strictly at presentation/CLI/UI boundaries.
* **Centralized Configuration & Single Source of Truth**:
  * Never embed magic constants, fixed paths, or unmanaged environment queries inside nested components. Inject operational parameters through centralized, strongly typed configuration objects.
  * Maintain exactly one authoritative configuration file per tool (e.g. consolidate linter, type checker, and test settings in `pyproject.toml` rather than duplicating across shadow dotfiles).
* **Rule of Three Refactoring**:
  * Avoid premature abstraction, but never tolerate unmanaged copy-paste drift: when a pattern, path sanitation routine, or validation check appears for the third time ($N \ge 3$), extract and consolidate it into a tested shared utility.
* **Pragmatic File Size Limits**:
  * Keep files below **~750 lines** as a practical upper bound for cohesion; small, single-purpose modules (e.g. domain exceptions, focused interfaces) are encouraged and must never be padded or merged artificially.
  * Split files only when they accumulate distinct, divergent responsibilities. Do not fragment readable declarative tables, configuration mappings, or cohesive schema definitions purely to satisfy an arbitrary line limit.

---

## 4. Robust Code Construction & Quality
* **Flat Control Flow & Guard Clauses**:
  * Use early returns, aborts, or error raises to eliminate nested conditional pyramids.
  * Maintain a maximum of **3 nested control-flow levels** (`if`/`for`/`while`/`try`) inside a function body.
* **Focused Scope & Single Level of Abstraction**:
  * Functions must operate at a uniform level of abstraction without mixing high-level orchestration with low-level byte/string manipulation.
  * Avoid extracting trivial helper functions if doing so breaks structural continuity in switch/match statements or declarative definitions.
* **Command-Query Separation (CQS) & Pure Functions**:
  * A function should either perform a state mutation (Command) or return a computation/value (Query), not both implicitly.
  * Pure functions and helper utilities must not mutate input arguments in-place unless explicitly documented (e.g. suffix `_in_place`).
* **No Boolean Behavioral Flags**:
  * Do not pass positional boolean parameters that fork a function into two unrelated execution paths. Decompose divergent logic into dedicated functions or use explicit enums/configuration objects (idiomatic keyword-only option flags at API/IO boundaries remain permissible).
* **Deterministic Resource Management & Process Lifecycle**:
  * Acquire and release external resources (file handles, network sockets, unmanaged memory buffers, synchronization locks) strictly via deterministic scoping constructs (context managers, `using` blocks, or `finally` blocks).
  * Terminate external processes strictly when spawned by the current session and their identity is positively verified (via active process handle or verified PID + creation timestamp/command line). Never terminate processes via blind port scanning or unvalidated PID files.
* **Thread Safety & Atomic State Operations**:
  * Guard shared mutable resources using explicit synchronization primitives or thread-safe channels.
  * Ensure file writes, exports, and persistent state mutations are idempotent and atomic to prevent state corruption during interruptions.
  * **Subscribe Before Dispatch**: In asynchronous or event-driven systems (WebSockets, message queues, reactive callbacks), establish listeners and subscription channels *before* dispatching the action or request that triggers the events.
* **Platform-Agnostic System Access**:
  * Avoid hardcoding platform-specific paths, line endings, or shell conventions. Use standard cross-platform path resolution libraries and encapsulate native OS calls behind environment guards with safe fallbacks.
* **Actionable Diagnostics & Structured Logging**:
  * User-facing and log errors must clearly convey: 1) What failed, 2) The root cause, and 3) Concrete recovery steps.
  * Use structured loggers with contextual metadata rather than unstructured console print statements.
* **Dead Code Elimination**:
  * Prohibit commented-out code, unreachable branches, and unused variables. Leave touched files cleaner than found by removing dead imports and unreferenced local utilities in the immediate scope.

---

## 5. UI, Presentation & Integration Standards
Where applicable to interactive, web, or host-application UIs:
* **Decoupled Styling**: Keep presentation styling separated from execution logic. Avoid injecting raw styling attributes directly into component scripts.
* **Input Sanitization & Output Encoding**: Sanitize and escape all external user inputs across UI and API boundaries to prevent injection vulnerabilities.
* **Asynchronous Resilience**: Client views and dashboards must handle connection interruptions, sleep states, and background throttling gracefully by refreshing state upon re-focus.
* **Visual & Behavioral Verification**: Validate interactive components through empirical rendering checks, layout verification, and console inspection to confirm zero unhandled runtime errors.

---

## 6. Version Control & Commit Standards
When formulating Git commit messages, adhere strictly to the following standards:

* **Format**: A single subject line, optionally followed by an empty line and a concise explanatory body.
* **Subject Line**:
  * Limited to **50 characters or fewer**.
  * Capitalized initial letter; no trailing period.
  * Written strictly in the **imperative mood** (e.g., "Fix", "Add", "Refactor", never "Fixed" or "Adds").
  * Prefixed with the target component or scope in brackets (refer to [`.agents/PROJECT.md`](PROJECT.md) or `KNOWLEDGE.md` for repository-specific component tags).
* **Message Body**:
  * Focus on the **rationale** behind the change and any breaking behavioral implications, not a literal play-by-play of the diff.
* **Output Format**: When asked solely to draft a commit message (or once the Section 7 Pre-Commit Audit has already passed), return solely the raw commit message text without conversational preamble or meta-commentary.

---

## 7. Quality Gate & Pre-Commit Audit
Before any commit or push operation is executed (or when the user requests a commit/pre-commit check), follow these steps:

* **CI Parity Gate**: For any code change, execute the project's central verification script (as documented in [`.agents/PROJECT.md`](PROJECT.md) or `KNOWLEDGE.md`) to ensure formatters, linters, static type checkers, and automated regression suites pass deterministically. Skip for pure documentation or comment changes.
* **Subagent Pre-Commit Audit (`pre_commit_auditor`) — Large or Critical Changes Only**:
  * **Default: Skip.** Do not spawn `pre_commit_auditor` for docs/configs, test-only edits, bugfixes, or small changes ($< 300$ changed lines) once the CI Parity Gate passes.
  * **When to trigger**: Spawn a `research` subagent (`Role: "Pre-Commit Auditor (pre_commit_auditor)"`) **only** for large cross-cutting changes ($\ge 300$ lines), security/concurrency/process-lifecycle logic, or on explicit user request.
  * **Scope**: Verify against `git diff` solely for objective `BLOCKER` issues (bugs, architectural boundary breaches, resource/security leaks, or missing negative tests). Ignore subjective style preferences.
* **Zero Regression Enforcement**: Commits and pushes remain strictly blocked until the CI Parity Gate passes (and `pre_commit_auditor` reports zero `BLOCKER` findings, if triggered).

---

## 8. Security, Data Privacy & Repository Hygiene
* **Zero Secret & Privacy Leakage**: Never commit real credentials, access tokens, API keys, private certificates, or confidential data. All test cases must use synthetic, procedurally generated mock data.
* **Fail-Closed Security Defaults & Untrusted Boundary**:
  * All authentication, authorization, capability pre-flight checks, and validation controls must fail closed (deny by default if tokens, configs, node capabilities, or states are missing, corrupted, or unqueryable) without testing backdoors or debug overrides in production handlers.
  * Localhost endpoints cannot be assumed trusted or single-user; multi-user environments (terminal servers, containers, shared hosts) expose local ports to all users on the host.
  * Confine and validate external or server-returned file paths against allowed root directory boundaries (e.g. `path.resolve().is_relative_to(root)`) before reading, writing, or unlinking files.
  * Never interpolate untrusted external inputs into shell command lines. Pass parameters strictly via environment variables, files, or structured argument vectors.
* **PII & Data Minimization in Telemetry**:
  * Logs at `INFO` or higher must never print raw personally identifiable information (PII), sensitive user identifiers, or full payload bodies. Restrict payload dumps strictly to local `DEBUG` logging.
* **Binary & Artifact Hygiene**: Never track heavy binaries, serialized weight files, build caches, or temporary runtime artifacts in version control.
* **Clean Working Tree**: Verify working tree hygiene prior to staging; ensure zero stray scratch files, logs, or untracked temporary assets remain.
