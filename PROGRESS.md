# Progress

## 2026-11-23: Document Harbor and BenchFlow integrations

- Resolution: Added a README News entry describing the BenchFlow and Harbor
  integrations, their supported commands, and links to the integration guides.
- Validation: `uv run pytest -q tests/test_readme_examples.py
  tests/test_benchflow.py tests/test_harbor_export.py tests/test_harbor_verify.py
  tests/test_harbor_aggregate.py` passed with 69 tests.
- Fix commit: `bd739ec`.

## 2026-10-30: Restricted Claude OS network isolation

- Problem: restricted disabled built-in search/fetch but CLI model traffic and
  Bash/MCP subprocesses shared an open container network, allowing external
  retrieval during generation.
- Resolution: Claude restricted OS runs select model-only by default. Disable
  container IP networking, drop capabilities, disallow privilege escalation,
  inspect effective Docker settings before start, and relay only fixed
  Anthropic Messages/count_tokens JSON requests over a per-attempt Unix socket.
  The upstream key remains on the host. Reject conflicting network overrides,
  task services, service MCP and host mounts without open-network fallback.
  Preserve explicit inherit mode and record requested/selected/enforced policy
  separately, including per-attempt startup checks and relay counters.
- Prevention: Docker CI now tests a bridge-reachable external canary against
  isolated concurrent containers. Regression coverage includes IPv4/IPv6,
  HTTP/DNS/subprocesses/proxies, route/auth pinning, redirect/server-tool/remote
  attachment rejection and cleanup. A real Claude 2.1.219 + curl image passed
  the Bash-tool test using a local Messages fixture, without commercial API
  calls or reference downloads. This verifies transport/network enforcement,
  not the behavior of every future CLI/model/provider version.
- Validation: baseline 433 passed; the new default-policy reproduction failed
  before implementation. Full suite: 3952 passed, 47 skipped, 24 deselected;
  network Docker/real-CLI suite: 30 passed; final portability and sandbox suite:
  97 passed, 2 skipped. Wheel/sdist build and strict Twine checks passed.
- Scope: model-only currently supports Claude with explicit API-key auth and
  local Linux Docker; other harnesses and legacy inherit retain their existing
  networking. Offline stdio MCP shares the same networkless container; service
  MCP and OAuth are rejected rather than claimed isolated. Historical network
  conditions cannot be repaired by rescoring.
- Final audit checks: persist the network policy in both agent_output and
  provenance while preserving only known API route identifiers across generic
  path redaction. The audit/runner/Docker/real-CLI suite passed 126 tests.
  Python 3.13 CI exposed a fixture race: immediate rejection could close the
  socket between separate HTTP header/body writes. Send complete fixture
  requests in one write rather than interpreting that BrokenPipe as a policy
  failure; kernel isolation behavior was unchanged.
- Implementation commits: `f38382a`, `beccb14`, `d8170c1`.

## 2026-10-30: SageMath and SymPy MCP

- Implementation: `a1d4201`; HTTPS/cleanup fix `be7c6b9`, paired-sidecar
  acceptance `3964990`, explicit Sage Python CA path `5cb778f` on
  `task-sage-sympy-mcp`. Main was not modified or integrated.
- Added separate `sagemath`/`sympy` catalog entries, shared native-program
  adapter with 11 tools, exact expression files, asynchronous jobs, timeouts,
  process-group cancellation and bounded binary/text transfer. Pin Sage 10.7
  amd64 image and SymPy 1.14.0 dependencies. Keep Sage mathematics packages
  separate from the MCP venv. Both instance stdio and offline internal HTTP
  work, including two backends in one task; no engine activation is required.
- Verification: final real local/Docker suite 16 passed; Python 3.11 and 3.13
  locked offline suites each 3925 passed, 45 skipped, 24 deselected. Real
  gpt-6.1-sol medium / Codex 0.162.1 via CodexCLIAdapter + OSSandbox covered
  all 11 tools in each representative run: Sage stdio 99.4 s and SymPy HTTP
  101.0 s, each 15 successful MCP calls. Saved objects match actual responses;
  independent factorial/integral/determinant/rational and byte checks pass.
- Lessons: the upstream Sage image lacks system CA roots, breaking live model
  HTTPS despite working local mathematics. Install roots and set Python's
  SSL_CERT_FILE explicitly; do not disable verification. Keep executable
  caches outside noexec /tmp and explicitly configure the stdio interpreter.
  Cleanup tests must inspect only their own containers when runs overlap.
  Accept MCP text JSON or structuredContent in evidence readers, including
  saved envelopes, without relaxing mathematical comparisons.
- Limits: native code has container privileges; no Mathematica compatibility,
  persistent sessions, GUI notebooks, optional Sage packages or full task
  generation/scoring acceptance is implied. See `docs/mcp/sage-sympy.md`.

## 2026-10-30: Restore synchronized agent instructions

- Problem: Wolfram integration updated `AGENTS.md` and `CLAUDE.md` with
  different wording, failing the existing synchronization check in both CI
  Python versions. Build and Docker integration jobs passed.
- Resolution: copy the fuller Wolfram guidance from `AGENTS.md` into
  `CLAUDE.md`, preserving the license and runtime limitations.
- Prevention: include `tests/test_ci_workflow.py` in integration checks and
  run the locked CI environment; a custom MCP development venv is not a
  substitute for the repository-wide CI suite.
- Fix commit: `83747c0`.

## 2026-10-29: Wolfram MCP deployment and native execution

- Implementation: `868bd4890117c788d90e021b78774c3cffc9b662` on
  `task-wolfram-mcp`; main was not modified or integrated.
- Problem: Mathematica needs a real licensed runtime, not just MCP JSON. The
  published official image is Engine 14.3 / AgentTools 2.2.0, while current
  source requires 15.0; fresh sandbox HOME also loses preinstalled paclets.
- Resolution: pin the published image/source, forward official MCP content,
  add independent native WL jobs, exact InputForm/WXF and file transfer,
  and seed package/data state in an isolated executable per-server HOME.
  Extend services with scoped env references and bounded memory/CPU options;
  retain offline networking and no workspace/auth mounts.
- Verification: related suite 1525 passed, 31 skipped, 2 deselected. Final
  SDK/image/service suite 28 passed, 2 skipped; the skips are licensed stdio
  and HTTP scientific acceptance. Both science/Codex images built, and the
  unlicensed real image fails explicitly with clean MCP stdout. New service
  Docker-start timeout test also confirms cleanup registration and env-file
  deletion. An additional real framework-managed offline sidecar protocol test
  passed, checking service-only credential delivery, no shared workspace,
  HTTP file transfer and cleanup. Normalize both text JSON and structuredContent
  in test clients; untyped dict-returning SDK tools may use text JSON.
  These suite counts overlap and must not be added together.
- Limitation: the user confirmed no Wolfram license is currently available
  and requested implementation first. No real mathematical, frontend or
  Codex model acceptance is claimed. Licensed tests and operator commands
  are in `docs/mcp/wolfram.md`. Keep those checks separate from protocol
  fixtures, and validate container-specific license rights before activation.

## 2026-10-29: Add CITATION.cff and README BibTeX for the paper

- Problem: the repository linked arXiv:2608.17271 but had no citation
  metadata, so GitHub showed no "Cite this repository" entry and users had to
  build their own BibTeX.
- Resolution: add `CITATION.cff` (CFF 1.2.0, validated with cffconvert 2.0.0)
  whose `preferred-citation` is the arXiv article, and a README `## Citation`
  section. The BibTeX entry uses the Google Scholar form (`zhou2026asi`,
  `@article`, `journal={arXiv preprint arXiv:2608.17271}`, `year={2026}`) with
  the full 42-author list from arXiv; Scholar's own export truncates after 10
  authors with `others`. The arXiv DOI is `10.48550/arXiv.2608.17271`.
- Prevention: `test_citation_metadata_matches_readme_and_paper` checks that
  `CITATION.cff`, the BibTeX entry and the README author header keep the same
  authors in the same order. If the author list changes, update all three.
- Commit: `d960dec`.

## 2026-10-29: Prepare the 0.3.0 package release

- Problem: PyPI still served 0.2.0 while main included Harbor integration,
  OS-sandbox MCP deployments and the BenchFlow scoring-input fix.
- Resolution: bump project, runtime and lockfile versions together to 0.3.0,
  document release contents and upgrade commands, and validate wheel/sdist
  installation in clean Python 3.11 environments. Keep scientific MCP scripts,
  task bundles and Docker resources in the repository rather than PyPI artifacts.
- Prevention: release checks compare both CLI aliases, distribution metadata
  and runtime version, and inspect artifact contents. The full suite exposed a
  metadata test hard-coded to 0.2.0; compare the reported version to the package
  version instead so future releases do not fail on a stale test literal.
- Release preparation commit: `bd47058`.

## 2026-10-29: BenchFlow immutable scoring inputs and runtime parity

- Problem: `benchflow-score` passed persisted model outputs directly to the
  evaluator, so data-dependent scorers silently lost points when original
  instance `data/` was absent from those outputs. Task runtime preparation also
  differed from local `score`.
- Resolution: build a local-scoring `_ScoreJob` and reuse its temporary staging,
  runtime preparation, evaluation and failure records. Opted-in runtimes load
  scorers in a fresh worker. Preserve original artifact hashes and Judge scope;
  reject symlink roots and input overwrites, redact evaluator diagnostics, and
  serialize invalid evaluations as `score: null` with `failure_kind`.
- Prevention: test data-dependent parity against standard scoring, immutable
  outputs, missing/unsafe inputs, runtime setup/activation, valid zero-score
  submissions and CLI JSON serialization. Consumers must exclude invalid
  evaluations from score aggregates instead of coercing null to zero.
- Verification: baseline 60 tests passed; five new regressions failed before
  the fix. Final related suite: 249 passed. Offline replay of both reported
  tasks at B1–B4: all eight totals and complete gate/scorer details equal
  standard scoring, with original model outputs unchanged and no model calls.
  Evidence and reusable replay script are retained in the companion
  `/home/ubuntu/Projects/asibench-fix` artifact repository. This is not a
  full 240-cell rescore.
- Implementation commit: `38f6ba3`.

## Flaky parallel local-scoring test

- Problem: `test_parallel_local_scoring_is_bounded_isolated_and_ordered` failed
  intermittently on CI with `[100.0, 100.0, 0.0]`. The test scorer kept b1
  alive for at most 3 s waiting for b3, but b3 is a fresh spawn whose cold start
  (interpreter + litellm import via `ai4sci_bench.scorers`) often takes longer,
  so b3 ran alone and scored 0. b1 also polled the short-lived `b3.started`
  marker and usually missed it, so it always waited out the full timeout.
- Resolution: b1 now waits on the persistent `b3.ready` handshake; all barrier
  timeouts are 30 s safety nets that cost nothing on the happy path.
- Prevention: never bound a cross-process test barrier by a timeout shorter
  than a worker cold start; wait on markers that are not deleted.
- Implementation commit: `5109452`

## Task-scoped evaluator runtimes

- Problem: MPSC duplicated its dependency specification inside the scorer and
  attempted to create a task environment during evaluation. A scoring worker
  without the external `uv` executable therefore reported all levels as
  evaluator runtime failures even though the task metadata declared the needed
  SciPy/CVXPY solver packages.
- Resolution: add the opt-in `evaluation.runtime: task` contract. Local scoring
  now prepares and reuses the task's declared runtime before loading its scorer,
  injects the verified interpreter and site-packages into a fresh worker, and
  leaves non-opted-in tasks on the existing path. MPSC now uses `task_meta.yaml`
  as its only dependency source and reuses the framework runtime.
- Prevention: runtime setup is deduplicated by environment cache key, fails
  closed on Python minor-version mismatch, classifies setup failures as evaluator
  infrastructure errors, and falls back to standard-library `venv` when `uv` is
  unavailable but the current interpreter satisfies the task requirement.
- Verification: full default suite `2433 passed / 2 skipped / 24 deselected`;
  final MPSC runtime-reuse regression file `7 passed`; diff checks clean.
- Implementation commit: `35bd147`

## 2026-09: Scientific MCP catalog and integrations

- Added auditable MCP profiles and integration helpers for scientific
  simulators, CAD/FEA, EDA, robotics, flight, traffic, instrumentation, and
  laboratory tooling. Catalog entries remain operator-configured and do not
  bundle proprietary software or credentials.
- Verification: MCP catalog and integration tests pass; external runtimes are
  tested separately when locally available.
- Implementation commits: `74aeeea`, `72ccba8`, `98be95e`.

## Public formal-task scorers without GT disclosure

- Problem: formal task scoring logic was not auditable in the public repository,
  while publishing the private task tree directly would also expose GT
  generators, generation settings, references, and private solver assets.
- Resolution: import scoring-only contracts for all 60 formal tasks, 57 custom
  scorers, and one required scorer helper from source revision `f7d41c97`; strip
  every `generation` block and exclude every generator/reference asset.
- Prevention: `config/public_scorers.json` is the exact scorer allowlist and new
  fail-closed policy tests require scoring-only YAML, compile every custom
  scorer, and reject formal-task GT generators, reference specs, protected
  directories, undeclared files, secrets, and symlinks.
- Verification: source audit matched all 60 evaluation configs and normalized
  scorer blobs; default suite `2093 passed / 4 skipped / 22 deselected`; wheel
  and sdist passed `twine check --strict` and contained zero task files.
- Implementation commit: `af3c525`

## Latest-paper README alignment

- Problem: the README contributor list lagged the latest paper, and its compact
  B1–B4 description omitted the matched-condition controls and precise
  information boundaries used to measure scientific autonomy.
- Resolution: synchronize the front-page contributor order and new contributor,
  document the four guidance conditions, add the paper's long-horizon execution
  scale, and align task-submission requirements with the 15-step Guided Flow.
- Prevention: compare future README revisions directly against the paper's title
  page, benchmark-design section, author appendix, and contribution appendix;
  retain the user's decision not to include a separate main-findings section.
- Verification: default suite `2090 passed / 4 skipped / 22 deselected`; wheel
  and sdist both passed `twine check --strict` with the updated README metadata.
- Implementation commit: `7f793b5`

## Model versus agent-harness extension contract

- Problem: user documentation listed configurable adapters but did not explain
  whether a future model or a wholly new agent harness requires framework work;
  Getting Started also overstated third-party routing as supported by every
  adapter.
- Resolution: document that compatible new models normally use the existing
  harness plus `--agent-config`, while new harnesses can start with generic
  `--agent-cmd` but require a new adapter for first-class integration and Docker
  `os` support.
- Prevention: README regression coverage requires both the model and harness
  extension paths to remain explicit in README and Getting Started.
- Verification: README tests pass 7 cases; the default suite passes `2086
  passed / 2 skipped / 22 deselected`.
- Implementation commit: `94cce96`

## CI public-tree compatibility

- Problem: the first online CI run failed because tracked `AGENTS.md` was a
  symlink, which the repository's public-tree secret-container policy rejects;
  the initial Actions versions also emitted Node.js 20 deprecation warnings.
- Resolution: store `AGENTS.md` as a regular copy of `CLAUDE.md`, test that the
  two remain identical, and move checkout, setup-uv, and artifact upload to
  current Node.js 24 action releases.
- Prevention: run the full suite only after new files have been staged so
  `git ls-files` policy checks see their final tracked modes, and verify the
  real GitHub Actions run after every workflow change.
- Verification: public-policy and CI regression tests pass; the full Python
  3.11 suite passes `2085 passed / 2 skipped / 22 deselected`.
- Implementation commit: `84c5308`

## Locked CI and package verification

- Problem: tests and packaging checks existed only as manual instructions, so
  pushes and pull requests could merge without exercising them; the latest
  README also omitted a still-required legacy CLI compatibility note.
- Resolution: add a read-only GitHub Actions workflow that tests the locked
  environment on Python 3.11/3.13, builds and validates wheel/sdist artifacts,
  installs the wheel cleanly, and exposes one stable `CI required` gate; restore
  the README compatibility note and document the library lockfile contract.
- Prevention: regression coverage locks the workflow triggers, permissions,
  locked test commands, package checks, aggregate gate, and identical regular
  copies of `AGENTS.md` and `CLAUDE.md`.
- Verification: full offline suite passes `2084 passed / 2 skipped / 22
  deselected` on both Python 3.11 and 3.13; `twine check --strict`, clean wheel
  installation, and both CLI smoke tests pass.
- Implementation commit: `624e8b0`

## README fenced-code rendering

- Problem: an extra `````bash`` opener before explanatory prose caused CommonMark
  to render the following paragraphs, heading, and task table as one code block.
- Resolution: remove the stray opening fence so only the runnable shell commands
  remain fenced.
- Prevention: a README regression test now detects headings swallowed by fenced
  code and unclosed fences.
- Verification: `tests/test_readme_examples.py` passes 6 tests; the default suite
  passes `2083 passed / 2 skipped / 22 deselected`.
- Implementation commit: `34c525f`

## Offline-safe current-contract tests

- Problem: nine assertions still encoded retired local scoring, pre-protocol API
  setup, one-level instance counts, and old Codex/scorer behavior. Two permanently
  skipped VIC tests referenced a removed task, live model/CLI tests ran under the
  default command, and dependency metadata tests emitted deprecation warnings.
- Resolution: remove retired local-score and VIC tests; update useful API,
  generator, parallel/resume, scorer, and Codex coverage to current contracts;
  exclude `integration` and `e2e` markers by default; record dependency versions
  through distribution metadata.
- Prevention: external tests require explicit `-m integration` or `-m e2e`, prompt
  fixture rewriting now fails loudly if its source block changes, and the missing
  dependency test contains a real assertion.
- Verification: default offline suite `2081 passed / 2 platform skips / 22 external
  tests deselected`; integration and e2e collections contain 20 and 2 tests.
- Implementation commit: `e9beb66`

## PyPI wheel sandbox runtime root

- Problem: `BenchmarkOrchestrator` inferred the repository root from
  `__file__`. In a wheel this resolves to `site-packages`, so `task` and
  `linux_ns` task environments attempted `uv pip install -e site-packages` and
  failed before the agent started; related `os` setup paths also treated the
  installed package directory as mutable runtime state.
- Resolution: resolve a real source checkout when present and otherwise use a
  writable `~/.asibench/runtime` root. Task environments install source
  checkouts editable, but wheel installations pin the active `asibench`
  distribution version. Wheel caches live under `~/.asibench/`. Run commands
  now fail before instance creation when Linux user namespaces or Docker are
  unavailable.
- Prevention: regression tests cover source and wheel install targets, runtime
  root fallback, and non-zero host-backend preflight failures.
- Verification: a clean 0.1.1 wheel created a nested task environment without
  treating `site-packages` as a project; the reported astronomy task started
  Codex under both `task` and Docker `os`. Docker sandbox self-test passed.
  The latest full suite passed 2079 tests with 18 skipped and the same 9 known
  unrelated failures.
- Implementation commit: `a851c48`

## PyPI 0.1.2 release preparation

- Problem: PyPI `0.1.1` predates the current public task-contract, documentation,
  CI, and CLI fixes on `main`.
- Resolution: synchronize every public framework version field at `0.1.2` and
  regenerate the development lock file before building release artifacts.
- Prevention: verify the wheel and sdist with strict metadata checks, scan both
  archives for private task files, and smoke-test both CLI entry points plus a
  public seed42 pull from a clean wheel installation before uploading.
- Verification: default suite `2086 passed / 2 skipped / 22 deselected`; wheel
  and sdist passed `twine check --strict`, contained no private-file hits, and
  the clean-install seed42 nbody pull succeeded.
- Implementation commit: `5a1d457`

## GitHub-aligned PyPI publishing

- Problem: PyPI releases required a manual local upload and could drift from the
  source and version published on GitHub.
- Resolution: publish only when a GitHub Release is published, require its tag to
  match the package version, rerun the locked suite, and build and validate both
  distributions before uploading with an Actions Secret.
- Prevention: a workflow regression test locks the trigger, read-only repository
  permission, tag/version gate, strict artifact validation, secret reference, and
  absence of token-shaped plaintext in the workflow.
- Verification: workflow tests `3 passed`; default suite `2087 passed / 2 skipped
  / 22 deselected`; `uv version --short` reports `0.1.2`.
- Implementation commit: `eee5c47`

## PyPI 0.1.3 release

- Problem: PyPI `0.1.2` did not include the current public documentation and the
  fixes that preserve pulled instance directories and distinguish unscored
  submissions from zero scores.
- Resolution: synchronize all public framework version fields at `0.1.3` and
  publish the matching `main` commit through the GitHub Release workflow.
- Prevention: require a clean locked test suite, strict wheel/sdist validation,
  an archive scan for benchmark-only files, and a clean-wheel smoke test of
  both CLI names plus a public Hugging Face pull before publishing.
- Verification: `2090 passed / 4 skipped / 22 deselected`; both distributions
  passed `twine check --strict`, contained no task prompts, generators, scorers,
  or references, and the clean Python 3.11 wheel pull from seed42 succeeded.
- Implementation commit: `d732b85`

## Clean public repository migration

- Problem: exporting the latest private-repository tree verbatim would have
  republished 37 prompt, generator, scorer, and reference files from five
  formal benchmark task directories, even without copying Git history.
- Resolution: build the new public repository from a fresh object database,
  retain only `task_meta.yaml` in formal task directories, and keep
  `tasks/_template/` as the sole framework-level author scaffold.
- Prevention: the public-task policy and documentation now enforce the
  metadata-only boundary, and migrations verify both the staged tree and the
  absence of old commit objects before pushing.
- Verification: public-policy tests passed `13 passed`; the complete default
  offline suite passed `2087 passed / 2 skipped / 22 deselected`.
- Implementation commit: `a877776`

## Restore allowlisted public task examples

- Problem: the clean repository migration also removed the five intentionally
  public, end-to-end sample tasks used to demonstrate task authoring and local
  scorer integration.
- Resolution: restore exactly the 37 prompt, GT generator, scorer/configuration,
  and reference files belonging to the five allowlisted samples.
- Prevention: `config/public_examples.json` and the public-task policy test keep
  every other formal task metadata-only and reject unlisted private-like files.
- Verification: focused policy/lifecycle tests passed `27 passed`; the complete
  default offline suite passed `2087 passed / 2 skipped / 22 deselected`.
- Implementation commit: `989808e`

## CLI Task Draft upload with browser confirmation

- Problem: `asibench task submit` only opened a blank Portal form, forcing
  authors to select the same files and re-enter evidence they already prepared
  locally.
- Resolution: authenticate with a manually created Portal PAT, exact-sync the
  complete Task-relative file snapshot into an owner-only Draft, and open that
  Draft for file/field review while keeping final submission browser-only.
  `task_submission.yaml` carries private author evidence without entering Task
  repository exports.
- Prevention: CLI tests cover safe file collection, hidden token validation,
  credential reuse, Draft-only behavior, exact snapshot reconciliation, and
  headless failure; Portal tests enforce strict manifest validation and the
  export exclusion.
- Verification: after rebasing onto the public-scoring release, the public suite
  passed `2102 passed / 2 skipped / 22 deselected`; Portal CLI-sync tests passed
  `76 passed`; Portal frontend passed `63` contract tests, `2` WebKit tests, and
  the production build. A live CLI-to-WebKit E2E reached 100% completeness,
  verified ten exact files, clicked the browser-only final submit, froze R1,
  and excluded the Portal-only manifest from export.
- Implementation commit: `9161998`

## Split public seed31415 and private seed42 scoring

- Problem: both fixed seeds were documented and enforced as website-only even
  though seed31415 intentionally publishes references, while the puller could
  also copy a cached `reference/` tree for private seed42.
- Resolution: add a standalone `asibench score --repo seed31415` path that uses
  GitHub scoring contracts and public HF references without rewriting run
  results; reject seed42 before path access and filter its references during
  both snapshot download and cached-tree copying.
- Prevention: regression tests lock the seed-specific CLI boundary, independent
  non-official report, source-result immutability, deferred scientific imports,
  and two-layer seed42 reference exclusion.
- Verification: a real GPT-5.5 medium seed31415 B1 result passed both hard gates
  and all four scorers; real HF pulls contained 0 seed42 reference files and 6
  seed31415 reference files; the full suite passed `2112 passed / 4 skipped /
  22 deselected`; wheel/sdist strict checks passed and contained no task files.
- Implementation commit: `573c760`

## Restrict official result submissions to seed42

- Problem: `asibench submit` documented the private-reference seed42 workflow
  but accepted seed31415, unknown-seed, and mixed-seed result directories; the
  optional `--benchmark-repo` value was unvalidated provenance rather than an
  enforcement boundary.
- Resolution: validate every result `instance_id` before creating the bundle,
  reading credentials, or contacting Portal; accept only the seed42 suffix and,
  when supplied, the seed42 alias or canonical Hugging Face repository ID.
- Prevention: regression tests cover seed31415, unknown and mixed seeds,
  repository mismatch, both valid seed42 repository spellings, and failure
  before authentication or bundle creation.
- Verification: focused submission/scoring/documentation tests passed `37
  passed`; the full offline suite passed `2119 passed / 4 skipped / 22
  deselected`; wheel and sdist passed `twine check --strict` and contained no
  task or reference files.
- Implementation commit: `1f3d6bc`

## Publish the ASI-Bench arXiv link

- Problem: the README carried the paper title but did not link readers to the
  published manuscript.
- Resolution: add the arXiv paper as a header badge, a dedicated Paper section,
  and a Resources-table entry.
- Prevention: README regression coverage locks the exact title and arXiv URL.
- Verification: focused documentation/packaging tests passed `12 passed`; the
  full offline suite passed `2120 passed / 4 skipped / 22 deselected`.
- Implementation commit: `c7dbf6e`

## Gate contributed-task difficulty on B3 and B4

- Problem: the difficulty check applied one default ceiling of 50 to every
  prompt level, although task acceptance should constrain only the low-guidance
  B3/B4 conditions and leave B1/B2 unrestricted.
- Resolution: record B1/B2 as `RECORDED`, gate only B3/B4 at a strict mean-score
  ceiling below 40, reject CLI thresholds above 40, and restrict catalog
  flagging to B3/B4.
- Prevention: terminal, JSON, Markdown, CSV, CLI, persistence, catalog, template,
  and documentation tests cover 100-point B1/B2 acceptance, 39.9-point B3/B4
  acceptance, the strict 40-point failure boundary, and threshold bypass
  rejection.
- Verification: focused policy tests passed `173 passed`; the full offline suite
  passed `2123 passed / 4 skipped / 22 deselected`; wheel and sdist passed
  `twine check --strict` and contained no task or reference files.
- Implementation commit: `d5bd2d6`

## Release evaluator-only scorer runtimes in asibench 0.1.4

- Problem: `asibench==0.1.3` and the corresponding public task tree could not
  import six advertised seed31415 scoring contracts because their sandbox or
  task runtime dependencies were absent from the published artifacts.
- Resolution: release the public submission sandbox and four evaluator-only
  task runtimes introduced in `f77c6929`, then bump the package and runtime
  versions from 0.1.3 to 0.1.4 without changing dependency pins.
- Prevention: public policy tests import all six scorers using only public
  files, enforce exact helper allowlists, reject `generate_gt` imports, and scan
  evaluator runtimes for generator and hidden-reference symbols.
- Verification: the locked Python 3.11 offline suite passed `2128 passed / 2
  skipped / 22 deselected`; `asibench-0.1.4` wheel and sdist both passed
  `twine check --strict`.
- Release preparation commit: `5b172fff`

## 2026-08-26 — BenchFlow seed31415 scorer adapter

- Problem: BenchFlow had no stable single-attempt interface for feeding
  already-materialized seed31415 prediction artifacts into the public scorer,
  and could not receive machine-readable ScoreDetail/provenance output.
- Resolution: add `asibench benchflow-score` and the JSON manifest adapter.
  It validates the seed, instance suffix, reference location, task contract and
  optional scorer revision; hashes prediction artifacts; and emits gate/scorer
  details, status, revisions, framework version and harness/model/effort
  provenance. It never generates instances, imports `generate_gt.py`, or
  accepts seed42.
- Verification: adapter/policy/local-scoring tests passed `30 passed`; the
  complete public offline suite passed `2133 passed, 2 skipped, 22 deselected`;
  the built wheel contains `ai4sci_bench/benchflow.py`.
- Implementation commit: `a209722d`

## 2026-08-27 — Bind BenchFlow scores to strict run evidence

- Problem: `asibench run` returned zero after persisting failed agent attempts,
  and the BenchFlow scorer trusted a caller-supplied prediction directory
  without independently reading its ASI-Bench run result.
- Resolution: add opt-in `run --fail-on-agent-error`, evaluated from the final
  retry attempt after all evidence is saved; require a schema-v2 BenchFlow
  manifest to bind `run_result` to its persisted output directory and report
  separate attempt and evaluation statuses plus both artifact hashes.
- Prevention: CLI tests cover non-zero strict exits and recovered retries;
  adapter tests cover missing/mismatched run evidence and failed attempts.
- Verification: focused CLI/BenchFlow/reporting tests passed `163 passed`; the
  complete public suite passed `2138 passed, 2 skipped, 22 deselected`; the
  previous real seed31415 B1 failure is now reported as `attempt_failed` while
  retaining `evaluation_status=completed` and scorer details.
- Implementation commit: `77c394d`

## 2026-08-27 — Preserve API provenance and clarify BenchFlow status

- Problem: persistence path sanitization restarted its absolute-path match at
  the second slash of an HTTP(S) URL, turning endpoints such as
  `https://api.apexin.ai/v1` into `https:/<abs_path>`; BenchFlow also exposed
  the ambiguous raw attempt value `failed` alongside scorer completion.
- Resolution: protect complete HTTP(S) URL spans while redacting host paths in
  surrounding text, and normalize attempt outcomes to `execution_failed`,
  `execution_timeout`, and `execution_incomplete` while retaining independent
  `evaluation_status`.
- Prevention: persistence tests cover API endpoints, URL paths/query strings,
  mixed URL/host-path text, and final result provenance; BenchFlow tests cover
  failed, timed-out, and incomplete execution states.
- Verification: focused regressions passed `18 passed`; the complete public
  suite passed `2144 passed, 2 skipped, 22 deselected`; the real seed31415 B1
  failure now reports `attempt_status=execution_failed` with
  `evaluation_status=completed`.
- Implementation commit: `db57b7a`

## 2026-08-29 — Native pi/opencode PR audit fixes

- Problem: PR #4's two native adapters validated raw constructor arguments
  before resolving `api_key_env`/`api_base_env`, and persisted provenance could
  expose credential values. The PR also lacked live CLI evidence.
- Resolution: resolve environment-backed credentials before validation and
  native-provider selection; recursively redact credential config keys while
  retaining endpoint values; record verified CLI baselines and document live
  `--version`/`--help` probes.
- Verification: focused additions passed `11 passed`; full public suite passed
  `2239 passed, 2 skipped, 22 deselected`; npx probes returned pi `0.84.3` and
  opencode `1.17.15` with the documented flags. Docker daemon was available,
  but no global CLIs were installed, so no fake container smoke result was
  recorded.
- Commits: implementation and tests are in the local public branch; parent
  submodule remains local and unpushed.

## 2026-08-31 — Native adapter real Docker and seed31415 closure

- Problem: mock tests did not reveal that Docker installed pi through a
  floating npm tag (`0.74.2`), reused stale agent images after CLI/base changes,
  passed OS prompts in argv, used Node 20 although pi `0.84.3` requires Node
  `>=22.19`, installed task packages as an unprivileged build user, and dropped
  native token cost from produce-only result JSON.
- Resolution: pin pi `0.84.3` and opencode `1.17.15`; use Node 22 and Docker
  stdin; bind agent image tags to the base schema and exact install command;
  install overlays as root then restore agent ownership/non-root runtime; carry
  `CostInfo` through the produce-only branch.
- Verification: native/OS regression passed `218 passed`; the built wheel
  contains both native adapters and trajectory extractors. Real Docker
  runs used Node `22.23.2`, exact CLI versions, API-key env injection and image
  SHA provenance. Formal seed31415 B1 completed for both adapters: Pi used 5
  turns/22 tools/74,157 tokens, OpenCode used 11 turns/21 tools/95,728 tokens;
  both produced the required files and scored `93.02/100` locally. Persisted
  results contain no API key.
- Prevention: never use floating CLI tags in evaluator images; every overlay
  cache key must include its parent image and installation recipe; real Docker
  acceptance is required when a native CLI schema changes.
- Implementation commit: `8bc8b8e405d1e97133d26fea7eab425249f5f0c4`.

## 2026-09-03 — Runtime LLM/VLM Judge API routing

- Problem: public Gemini-based scorers could use provider-default credentials,
  but users could not safely select a custom Judge endpoint, key variable, and
  protocol from `score` or `run-score`; gateway secrets risked being placed in
  task configuration or command-line JSON.
- Resolution: add `--judge-api-base`, `--judge-api-key-env`, and
  `--judge-api-protocol` (plus `ASIBENCH_JUDGE_*` equivalents) to public scoring
  entry points. Text, VLM, BenchFlow, and the CMOS custom scorer now share one
  runtime resolver for native providers and OpenAI-compatible gateways such as
  TokenRouter.
- Prevention: only an environment-variable name crosses the CLI; secrets are
  redacted from errors, retry logs, raw responses, and reports. `run-score`
  removes dedicated Judge credentials from the agent-run child without
  disabling an evaluated agent's own dotenv behavior.
- Verification: focused Judge/local-score/BenchFlow tests passed `234 passed`;
  the complete offline suite passed `2305 passed, 2 skipped, 22 deselected`
  after rebasing onto `db94593`.
- Implementation commit: `d64663a`.

## 2026-09-04 — BenchFlow workflow migration

- Problem: the standalone `JiangyuZhou1/ASI-Bench-benchflow` repository carried
  a complete operator workflow, while the public main branch documented only
  the manifest boundary. Directly replacing files from the fork would also
  remove newer Judge routing, run-score, and harness-isolation changes.
- Resolution: confirm that main already contains the BenchFlow schema-v2
  adapter, strict attempt-status handling, CLI, and tests, then migrate only
  the missing end-to-end README workflow. Adapt the clone URL to the canonical
  repository and retain the newer runtime Judge API contract.
- Verification: `tests/test_benchflow.py tests/test_cli.py` passed `152`; CLI
  help and the persisted result/output naming contract were checked against
  the documented commands.
- Prevention: when importing from a long-lived fork, compare commit ancestry
  and feature-specific trees rather than copying the fork wholesale.
- Documentation commit: `ac8bd96`.

## 2026-09-04 — BenchFlow guide split

- Problem: the complete BenchFlow workflow made the top-level README much
  longer than the surrounding feature summaries.
- Resolution: keep a short BenchFlow overview and link in README, move the
  installation, run, manifest, scoring, status, retry, and Judge API details to
  `docs/guide/benchflow.md`, and add the guide to the documentation index.
- Verification: all local Markdown links from README and the guide index
  resolve; BenchFlow/CLI regression tests passed `152`.
- Prevention: README should provide feature discovery and route detailed
  operational workflows to focused guides.
- Documentation commit: `b068978`.
- Follow-up: move the short README overview out of `Contribute a task` and
  place it under Quick start → `Score locally or submit`, where the scoring
  integration belongs. Rename the heading to `BenchFlow integration`.
- Follow-up commit: `547d196`.

## 2026-XX: Harness home isolation (claude host HOME, kimi per-instance home)

- Problem: in host-side run modes (`--sandbox none|task|linux_ns`) the Claude
  Code CLI shared the ambient `HOME` across sequentially executed instances
  (session transcripts, `~/.claude.json` project history, auto-memory, user
  hooks/MCP all visible), and `kimi_code_cli` reused one adapter-level
  `KIMI_CODE_HOME` (with `sessions/` + `logs/`) for every instance, both on
  the host and via the `--sandbox os` rw mount. Only the OS-sandbox path was
  inherently safe (one-shot `--rm` container, fresh `HOME=/home/agent`).
- Resolution: `claude_code_cli` now builds a per-run isolated HOME under
  `.ai4sci-bench/claude_home/<run_key>/` copying only `.credentials.json` +
  `settings.json` (same surface as the OS-sandbox auth mounts) and forcing
  `HOME`/`USERPROFILE`/`CLAUDE_CONFIG_DIR` when `tool_mode != unrestricted`;
  `kimi_code_cli` now keys auto-generated homes by `run_key` under a temp
  root removed at teardown (explicit `kimi_home` stays shared by choice);
  `safe_run_key()` was hoisted into `subprocess_base.py` and codex refactored
  onto it (behavior-equivalent).
- Verification: 9 new unit tests (auth mirroring, memory-surface exclusion,
  per-run keying, `CLAUDE_CONFIG_DIR` override, unrestricted opt-out, kimi
  per-instance env/mounts, teardown); full suite `uv run pytest -q` →
  2258 passed, 2 skipped.
- Prevention: whenever a new harness adapter is added, enumerate every state
  directory it writes (sessions, history, memory, config) and decide per
  directory whether it must be per-run, shared-by-explicit-choice, or
  ephemeral; prefer mirroring the OS-sandbox auth surface so host and
  container runs stay comparable.
- Review pending: upstream issue #5, PR #6 (branch
  `task-harness-home-isolation`, implementation commit
  `12b62b2cbfe5d54d18aae454ac405f13b91d1467`).

## 2026-09: PR #6 execution-level isolation hardening

- Problem: PR #6 keyed Claude homes only by `instance_id + prompt_level`, left
  them on disk, used collision-prone truncated directory names, and initialized
  Kimi's temporary root without synchronization. Normal orchestrator runs also
  never invoked adapter teardown.
- Resolution: add a unique Claude execution root with teardown cleanup, append
  a SHA-256 suffix to sanitized run keys, lock Kimi root creation/cleanup, and
  guarantee orchestrator teardown on success and failure.
- Verification: added regressions for repeated identical run keys, sanitized-key
  collisions, concurrent Kimi first use, and exceptional teardown. Targeted
  adapter/runner tests passed `423`; the full offline suite passed `2263`, with
  `2 skipped` and `22 deselected`.
- Prevention: isolation identities must include both execution and instance
  scope; cleanup code is ineffective unless the workflow owner invokes it in a
  `finally` block; predictable truncated names require a content hash.
- Implementation commit: `bda8c3f`.
- Review follow-up: Copilot correctly identified that a host
  `CLAUDE_CONFIG_DIR` containing `~` was not expanded. Use `expanduser()` and
  cover credential discovery through a user-relative config path; also remove
  the unused Kimi test import. Targeted tests passed `424`; the full offline
  suite passed `2264`, with `2 skipped` and `22 deselected`.
- Review follow-up commit: `1bf84a0`.

## 2026-09: PyPI 0.1.5 release

- Problem: PyPI remained at `0.1.4` while `main` already contained the new
  BenchFlow adapter, Judge API routing, execution isolation hardening, and
  updated BenchFlow documentation.
- Resolution: bump the package and lockfile versions to `0.1.5`, validate the
  complete offline suite, and publish through the repository's tagged GitHub
  Release workflow.
- Verification: `uv run --project . python -m pytest -q` passed with `2305`
  tests, `2 skipped`, and `22 deselected`; `uv build` and strict Twine checks
  passed for both distributions.
- Prevention: publish from an annotated version tag only after the locked test
  suite and distribution metadata checks pass.
- Version bump commit: `1dc79cd`.

## 2026-09: Results-below-expectations troubleshooting

- Problem: user documentation listed `direct_llm` alongside agentic adapters
  without explaining that it is a single-turn, no-tool baseline, so users could
  mistake an unsuitable harness choice for unexpectedly weak model performance.
- Resolution: add a dedicated troubleshooting guide that separates execution,
  evaluation, and genuine low-score cases; explains when iterative CLI agents
  are a better fit; and covers artifacts, provenance, environment, timeout,
  transient API failures, and repeated-run variance. Link it from README,
  Getting Started, and the guide index.
- Verification: the documentation regression test passed and all relative
  Markdown links under README/docs resolved locally; the full offline suite is
  run before integration.
- Prevention: keep adapter capability recommendations tied to regression tests
  so documentation changes when harness behavior or public adapter names do.
- Implementation commit: `147ac23`.

## 2026-09: Agentic difficulty-evidence policy

- Problem: `difficulty-check` silently defaulted to the single-turn
  `direct_llm` adapter (and its legacy default model), allowing an otherwise
  easy iterative task to appear difficult because the baseline could not
  inspect, execute, and repair its work. Task Draft validation checked only the
  OS sandbox and reports did not expose complete effective agent provenance.
- Resolution: require explicit position-matched `--agent` / `--agent-config`
  values with a model; require at least one supported multi-turn harness;
  retain `direct_llm` only as an optional additional baseline; reject
  direct-only Task Draft evidence before authentication; and record agent,
  model, effort, measured CLI/adapter version, framework version, and sandbox
  in difficulty reports. Update the Codex CLI and Codex judge defaults to
  `gpt-5.6-sol` and synchronize the CLI/package version display with 0.1.5.
- Verification: policy, report, submission, adapter, judge, documentation, and
  static-validation tests passed `682`; the full offline suite is run before
  integration.
- Prevention: difficulty evidence must identify both model and harness, and a
  no-tool/single-turn baseline must never be the sole formal difficulty gate.
- Implementation commit: `47bf572`.

## 2026-09: Fix MPSC evaluator solution construction

- Problem: `math.mpsc_safety_filter` raised `TypeError: MPSCSolution() takes no arguments`
  because the public evaluator runtime declared fields on `MPSCSolution` without
  generating an initializer, while all solver paths instantiate it with values.
- Resolution: annotate `MPSCSolution` with `@dataclass`; add a regression test
  that imports the public runtime and constructs the value object using its
  keyword fields.
- Verification: the MPSC public-policy and regression tests pass (`20 passed`);
  full offline suite is run before integration.
- Prevention: whenever evaluator runtimes expose typed result records, test both
  construction and at least one scorer path instead of checking only syntax or
  class presence.
- Implementation commit: `5b40ad0`.

## 2026-09: Difficulty-check terminal progress

- Problem: `asibench difficulty-check` could spend hours inside an agent run
  without visible terminal feedback, leaving authors unable to tell which
  task, harness, prompt level, or instance was currently executing.
- Resolution: add an optional orchestrator instance-progress callback and use
  it to render durable global progress-bar lines before and after every
  difficulty instance. The output identifies task, agent/model preparation,
  B1–B4 level, instance ID, percentage, score, and failed/timeout state.
- Verification: add CLI regressions for level-aware 0–100% output and a runner
  regression for start/completion callbacks; the full offline suite passed
  `2316` tests, with `2 skipped` and `22 deselected`.
- Prevention: long-running author workflows must emit a visible stage before
  blocking external work begins, and progress hooks must remain optional so
  library callers and other CLI commands keep their existing output.
- Implementation commit: `b70cd1c`.

## 2026-09: Replace GPT-5.4 Judge configuration

- Problem: several formal image/text Judge contracts still selected GPT-5.4,
  while the requested review standard is GPT-5.5 at medium reasoning effort.
- Resolution: update all seven GPT Judge task contracts to `openai/gpt-5.5`
  with `reasoning_effort: medium`; add GPT-5.5 model resolution and forward
  reasoning effort through generic text/VLM and CMOS custom Judge paths.
- Verification: targeted Judge, CMOS, NNLS, and public-policy tests passed
  (`105 passed`); full offline suite passed `2320`, with `2 skipped` and
  `22 deselected`.
- Implementation commit: `97fef0e`.

## 2026-09: Remove remaining GPT-5.4 runtime references

- Problem: after migrating formal Judge contracts, CLI examples, compatibility
  mappings, and API test fixtures still referenced GPT-5.4, allowing accidental
  use of the retired Judge model.
- Resolution: migrate those runtime/test references to GPT-5.5 and remove the
  GPT-5.4 model aliases while retaining the existing GPT-5.5 OpenRouter alias.
- Verification: targeted CLI, Judge, CMOS, batch-record, issue-fix, and model
  API tests passed; the full offline suite passed `2320`, with `2 skipped` and
  `22 deselected`.
- Implementation commit: `ee139f0`.

## 2026-09: Synchronize framework version and Codex effort levels

- Problem: run metadata hard-coded framework version `0.1.3` while the package
  and CLI reported `0.1.5`; Codex CLI validation also rejected the installed
  CLI's supported `ultra` effort level.
- Resolution: derive metadata version from `ai4sci_bench.__version__` and add
  `ultra` to Codex adapter validation and regression coverage.
- Verification: targeted metadata, adapter, difficulty, and integration tests
  passed; `asibench --version` and metadata both report `0.1.5`.
- Implementation commit: `c653ec4`.

## 2026-09: Migrate Gemini scoring judges to GPT-5.5

- Problem: formal task scoring still selected Gemini for text and image Judge
  paths, and the generic Judge fallback defaulted to Gemini.
- Resolution: migrate all formal Gemini Judge contracts to `openai/gpt-5.5`
  with `reasoning_effort: medium`; change the generic Judge default likewise.
- Verification: public-policy coverage rejects Gemini Judge configs and checks
  all GPT Judge configs; targeted Judge and policy tests pass.
- Implementation commit: `8e474b7`.

## 2026-09: Add selected-agent overlays for custom task images

- Problem: `runtime.dockerfile` returned the task image directly, so formal task
  Dockerfiles had to bundle agent CLIs and could not provide agent-specific
  cache identities; the CMOS image also lacked regression coverage for Linux
  host UID remapping.
- Resolution: treat a custom Dockerfile as a reusable task base, layer only the
  selected agent CLI on top, include the task-base identity and exact agent
  install command in the overlay cache key, and keep no-agent runs on the task
  base. Remove bundled Claude/Codex CLIs from the CMOS base image.
- Verification: `218 passed, 2 skipped, 1 deselected` across the OS sandbox,
  pi, and opencode suites; the Docker integration test built the CMOS base and
  pi overlay, then passed ngspice, Python-package, pi CLI, agent-isolation, and
  UID/GID `12345:12345` HOME-write probes.
- Prevention: custom task Dockerfiles must provide task dependencies only;
  agent installation belongs to framework-managed, agent-keyed overlays with
  both mock coverage and an opt-in Docker runtime probe.
- Implementation commit: `361f093`.

## 2026-09: Close custom task image PR policy and CI gaps

- Problem: the CMOS `Dockerfile.os` was rejected by the fail-closed public-task
  policy, while its real UID-remapping and agent CLI probes were excluded from
  the required CI workflow; cache tests also did not directly prove that a
  Dockerfile content change invalidates the selected-agent overlay.
- Resolution: add an exact task-level public runtime allowlist, require it to
  match every formal `runtime.dockerfile` declaration, add the focused Docker
  integration suite to `CI required`, and cover both Dockerfile-content cache
  invalidation and the original Claude Code executable smoke path.
- Verification: public policy, task image, and CI workflow tests pass; the
  Docker integration suite validates pi and Claude Code overlays separately.
- Prevention: formal task runtime files must be explicitly allowlisted, and any
  custom-image agent regression must have both offline cache coverage and a
  required Linux Docker smoke test.
- Implementation commit: `41e5615`.

## 2026-09: Distinguish scorer failures from scored zeros

- Problem: the MPSC scorer caught trusted bundle/runtime failures and submitted
  controller failures under the same `setup_error` shape, so infrastructure
  failures could leave `scorer_error_count` at zero and depress aggregate scores
  as if the submission had legitimately scored zero.
- Resolution: classify MPSC evaluator/runtime/reference failures with
  `scorer_internal_error: true` while retaining submitted-code failures as
  scored-zero submission errors. Upgrade the seed31415 local report to schema
  v2, mark invalid evaluations with `final_score: null`, and exclude them from
  aggregate numerators and denominators while preserving legitimate zero scores.
- Verification: focused scoring, CLI, BenchFlow, policy, and fault-isolation
  tests passed (`197 passed`); the full offline suite passed `2350` tests, with
  `2 skipped` and `24 deselected`.
- Prevention: custom scorers must identify failure ownership explicitly, and
  aggregate reports must never serialize evaluator failures as numeric scores.
- Implementation commit: `68b599d`.

## 2026-09: PyPI 0.1.6 release

- Problem: the published `0.1.5` release predated the MPSC solution-constructor
  fix and the distinction between evaluator failures and legitimate zero scores,
  so Issue #2 did not yet have a complete released validation target.
- Resolution: synchronize the package, runtime, lockfile, and version regression
  at `0.1.6`, then publish the current public scorer contracts through the
  repository's tagged GitHub Release workflow.
- Verification: the full locked offline suite passed `2350` tests, with `2
  skipped` and `24 deselected`; wheel and sdist passed strict Twine checks; both
  CLI entry points reported `0.1.6`; and all six Issue #2 custom scorers imported
  against the built wheel in an isolated `asibench[full]` environment.
- Prevention: release validation must compare both package metadata and runtime
  `__version__`, and exercise public task scorers against the built wheel before
  publishing.
- Version bump commit: `80b0968`.

## 2026-09: Preserve model-call lifecycle evidence

- Problem: exported trajectories retained visible messages and tool events but
  did not preserve completion lifecycle boundaries, transport/process evidence,
  retry relationships, or empty-stream coverage gaps, so a non-empty-message
  count could be misread as a zero-percent model-call empty-response rate.
- Resolution: add versioned, adapter-aware model-call records and redacted raw
  sidecars; link provider and benchmark retries; restore records through the
  result loader; and add denominator-aware per-result and aggregate reporting.
  Codex agent turns are retained as coverage evidence but are not treated as
  provider completions unless an explicit provider boundary is emitted.
- Verification: the focused observability suite passed `25` tests; the full
  locked offline suite passed `2375` tests, with `2 skipped` and `24 deselected`.
- Prevention: call metrics must remain separate from visible trajectory metrics,
  unknown or malformed coverage must fail closed, and a numeric empty-response
  rate is valid only when every attempted-call boundary and content state is
  observable.
- Implementation commit: `43cf4ce`.

## 2026-09: Require trusted sandbox timeout markers

- Problem: OS and Linux namespace adapters classified any log containing the
  words `timed out` as a benchmark timeout, so successful agent output or an
  ordinary failed command could be mislabeled as `RunStatus.TIMEOUT`.
- Resolution: require a failed sandbox result plus the complete framework-owned
  timeout marker, and apply the shared check to every OS-capable CLI adapter.
- Verification: focused adapter regressions passed `474` tests; the full locked
  offline suite passed `2385` tests, with `2 skipped` and `24 deselected`.
- Prevention: timeout tests must cover genuine runner markers, successful logs
  containing timeout language, and malformed or unrelated failure messages.
- Implementation commit: `cc01f47`.

## 2026-09: Repair formal task scorer runtime inputs

- Problem: the Levin scorer looked for trusted training data in agent outputs,
  its search result type lacked the decorator required by its positional
  constructors, and the CMOS scorer still loaded the removed monolithic
  `task.yaml` before building its ngspice image.
- Resolution: read Levin training data from the reference bundle, make
  `SearchResult` a dataclass, and load CMOS metadata through the framework's
  split-aware `TaskLoader`.
- Verification: three regression tests failed before the fixes and passed
  afterward; public-policy and CMOS Judge tests passed, and the full locked
  offline suite passed `2388` tests, with `2 skipped` and `24 deselected`.
- Prevention: task scorer regressions must keep trusted inputs separate from
  submission outputs and exercise task runtime metadata through the same
  loader used by the framework.
- Implementation commit: `1dd3922`.

## 2026-09: Preserve Judge temperature for compatible endpoints

- Problem: LiteLLM treated an explicit OpenAI-compatible GPT-5.5 endpoint as
  native OpenAI and rejected the task's `temperature: 0` locally before any
  HTTP request, even though the configured gateway accepts that parameter.
- Resolution: centralize Judge temperature handling and send it in the request
  body for explicit `openai/` compatible endpoints, while retaining the normal
  top-level parameter and LiteLLM validation for native provider calls. Apply
  the same behavior to text, VLM, and both CMOS Judge paths.
- Verification: the actual LLM Judge completed successfully against the
  configured compatible endpoint with GPT-5.5, medium reasoning, and zero
  temperature; focused tests passed `105` tests, and the full locked offline
  suite passed `2390` tests, with `2 skipped` and `24 deselected`.
- Prevention: endpoint-override tests must assert the final LiteLLM request
  shape for every Judge implementation and separately preserve native-provider
  validation coverage.
- Implementation commit: `587b550`.

## 2026-09: Add bounded process-isolated local scoring

- Problem: public seed31415 scoring remained serial even when `run-score` used
  multiple agent workers, while custom scorers mutate process-global state and
  therefore cannot safely share concurrent threads.
- Resolution: add `score --parallel N` with full-batch preflight, fresh spawned
  processes per result, stable result ordering, atomic coordinator-owned report
  writes, fail-closed worker errors, Judge-secret redaction, cancellation
  cleanup, and cross-process Docker image build locking. Keep each result's
  gate/scorer/retry/Judge sequence serial, and place a phase barrier between all
  `run-score` agent jobs and per-repetition scoring to prevent nested fan-out.
- Verification: concurrency, process isolation, source ordering, serial parity,
  Judge override/redaction, crash/start failure, atomic report, CLI forwarding,
  and Docker lock regressions passed; the broader focused suite passed `427`
  tests with `1 skipped` and `2 deselected`; the full locked offline suite
  passed `2411` tests with `2 skipped` and `24 deselected`.
- Prevention: result-level concurrency must use isolated processes, preserve a
  single workflow-wide budget, never parallelize work inside a result
  implicitly, and classify all lost worker results as evaluator failures rather
  than valid zero scores.
- Implementation commit: `c908aed`.

## 2026-09-21 — CAD MCP 三项离线兼容修复

- Commit: `d697881` (`fix: add reproducible CAD MCP compatibility repairs`).
- 问题：SketchUp 的 FastMCP 构造参数不兼容；Fusion stdio 并非标准 MCP；
  CadQuery 同时存在 src 布局导入、Pydantic v2 和自定义 stdio 协议问题。
- 解决：独立上游副本修复，revision/SHA-256 固定补丁与依赖快照；提供先预检所有
  checkout 再应用的 helper；不改凭据配置，不捆绑软件。4 个 live 回归由红转绿，
  各发现 10 个工具；离线项目相关测试 16 passed。完整回归 2415 passed、2 failed，
  两失败在未修改 origin/main 同样复现（macOS linux_ns、临时路径假定），不是全绿。
- 避免复发：从安装包而非源码 cwd 验证导入；测试完整握手/列表/错误后存活；
  区分源代码生成与真实 CAD 执行；原始 CRLF patch 通过局部 attributes 保留字节。
  原始 smoke 安装和历史失败报告保留，不以 patched 本地通过冒称上游已修复。

## 2026-09-24: Preserve evaluator failures and local scorer inputs

- Problem: Judge transport failures lacked `scorer_internal_error`, so local
  scoring counted evaluator outages as valid zeros; local re-scoring also
  passed only persisted outputs to scorers and omitted immutable instance
  `data/` files available during the original run.
- Resolution: standardize evaluator failure kinds, exclude all evaluator
  failures with `evaluation_invalid` and a null final score, and construct a
  fresh per-job scorer workspace from validated instance data plus persisted
  outputs without mutating either source tree.
- Verification: focused Judge/local-scoring/fault-isolation/BenchFlow tests
  passed `101` tests; the full locked suite passed `2424` tests with `2 skipped`
  and `24 deselected`; bytecode compilation, distribution build, and
  `git diff --check` passed. Ruff was unavailable in the locked environment.
- Prevention: local-scoring regressions must cover serial and spawn-parallel
  data staging, bare and `data/`-prefixed input declarations, symlink and input
  overwrite rejection, legitimate submission zeros, and every canonical
  evaluator failure kind.
- Implementation commit: `b8dc871`.

## 2026-09-24: Validate all public task staging contracts

- Problem: local scoring treated every `input.files.name` as a literal path;
  expanded declarations such as `pairs/<ii>/source.npy` do not exist as
  literal files after instance materialization. The Max-3-SAT public scorer
  also classified a missing submitted `solver.py` as an evaluator failure.
- Resolution: score jobs now require only a declared, safe instance `data/`
  root and copy its complete materialized tree into the isolated scorer
  workspace. Missing contestant artifacts are explicitly `submission_error`
  results and remain valid scored zeros.
- Verification: all 60 formal seed31415 task metadata/evaluation contracts
  loaded, all custom scorer imports and scorer registrations passed, all 60
  real instance/reference bundles staged successfully, and a parallel empty
  submission smoke scored all 60 with `scorer_error_count: 0`. The full locked
  suite passed `2426` tests with `2 skipped` and `24 deselected`; `uv build`,
  bytecode compilation, and `git diff --check` passed.
- Implementation commit: `59b9b34`.

## 2026-09-29: Score runs that produced no files instead of aborting the batch

- Problem: when an agent wrote no files, `asibench run` created no `.outputs`
  directory, and `asibench score` preflight rejected the whole batch, so every
  other result went unscored. The documented contract is that missing
  predictions are submission failures (valid zeros).
- Resolution: preflight accepts a missing `.outputs` only when the result JSON
  itself records no outputs (no `persisted_outputs` with empty code/data files,
  or `persisted_outputs.dir: null`) and stages empty outputs; the task's gates
  and scorers then produce an ordinary zero. A recorded but vanished directory
  is still rejected.
- Prevention: `tests/test_local_scoring.py` covers both recorded-empty forms
  and the vanished-directory rejection.
- Implementation commit: `e7093ae`.

## 2026-09-29: Keep every produce-only retry attempt

- Problem: `_run_and_evaluate` returns early in produce-only mode (`score=False`,
  i.e. every `asibench run`) without setting `attempt`, so `--retries N` saved all
  attempts under the attempt-1 file name; only the last attempt survived on
  disk while the summary reported the best one. Existing retry tests all ran
  with scoring enabled and missed it.
- Resolution: set `attempt` on the produce-only `EvalResult`.
- Prevention: `tests/test_retry.py::TestRetryStrategyAll::test_produce_only_run_keeps_every_attempt`
  (red before the fix, green after); confirmed on AWS with `--retries 3`/`5`
  producing one result per attempt.
- Implementation commit: `0e43cdd`.

## 2026-09-29 – 2026-10-07: MCP end-to-end testing (L0–L2), ten servers and eleven fake tasks

- Problem: the MCP catalog survey only proved L0 (`initialize` + `tools/list`).
  Nothing showed that an agent inside `asibench run` really calls a tool and
  uses its result — a scorer sees only outputs and references, so a correct
  answer could have been produced any other way.
- Resolution: two levels on top of L0, with framework scoring unchanged.
  L1: `scripts/mcp/e2e/setup.py` clones each server at a pinned revision into
  its own interpreter (install modes `uv-sync-frozen` / `uv-pip-pinned` /
  `conda-explicit`, optional `host_requirements`) and `smoke.py <id>` calls every
  manifest tool over stdio against a reference computed outside the server
  process. L2: fake tasks in `examples/mcp-e2e-tasks/` (`status: test`, outside
  `tasks/`) run the normal generate → run → score path, and `verify_run.py`
  answers the separate question "did the answer come from the tool?" from the run
  artefacts and the task's `e2e_check.json` (`mcp_connected`, `tool_called`,
  `tool_correct`, `tool_chain`, `answer_from_tool`, `no_bypass`).
- Detail deliberately not duplicated here: upstream defects per server in the
  `e2e_smoke/servers/<id>.py` docstrings, install modes and host requirements in
  `scripts/mcp/e2e/README.md`, task design and tolerances in each
  `generate_gt.py` / `task_eval.yaml`, the `e2e_check.json` format in the
  `verify_run.py` docstring, test layout in TEST.md, result tables in both
  READMEs.
- Servers, tasks and implementation commits: pyscf L1 `77f0929`,
  `pyscf_rhf_energy` `3cb28d5` `1a225f1` `fa977ff` `e7093ae` `02d29cd`,
  `pyscf_bond_stretch` (two-tool chain, image result) `39745b3`, Codex CLI
  evidence `7455855`; arxiv L1 `c0fc58f`, `arxiv_search_snippets` (non-numeric
  answers, live data, web tools available) `1d1e6bc`; jsbsim L1 `747409d`,
  `jsbsim_engine_run` (stateful session, one-of tools) `6015365`; s4 L1
  `b513672`, `s4_grating_spectrum` (answers selected from returned arrays)
  `29ba5a5` and structured-output unwrapping `7b78b11`; psi4 L1 `7a9c5d9`,
  `psi4_opt_freq` (geometry-valued chain) `f4c48de`; rdkit L1 `8dc43e6`,
  `rdkit_conformer` (opaque-pickle chain, tool writes a file) `86905ae`;
  build123d L1 `6c8e727` (42 tools, closed-form CAD references),
  `build123d_plate_measure` (stateful CAD session, path arguments, binary
  artefacts) `73ea607`; gpaw L1 `22cd6b1` `929fa2f` `07899d6`,
  `gpaw_mos2_bandgap` (six-tool `run_id` chain, measured DFT reference)
  `fa97782` `2c85892` `ecde93d` `2ea3e7c`; quantum_espresso L0 `aba718b`
  `f9cf5e0`, L1 `c71f663` `b990157` (all 19 tools against our own `pw.x` runs),
  `qe_si_bandstructure` (five-tool result → argument chain through host paths,
  measured DFT reference with `--check`) `826c00b`; atomictoolkit L1 `1cf155c`
  (18 tools, 9 unusable as tri-state defects), `atomictoolkit_vacancy` (seven-call
  file chain through untracked path arguments, compared by file name) `803e92f`;
  openroad L1 `c396ccc` (first Node server: `npm-ci` installer and `executables`
  host probe; references from a closed-form LEF/DEF, the same `openroad` run
  directly, and a fake ORFS tree), `openroad_tiny_floorplan` (one interactive
  session, answers that must be numbers the session printed) `54bf973` `5e4ef51`.
- Framework and tooling work this produced: docs condensation `fe3651e`,
  verifier golden snapshot `b47c4f7`, verifier split into `e2e_verify/` with a
  strict spec parser `8ffc458`, `setup.py` installer registry `e24e8fc`, smoke
  scripts into `e2e_smoke/` with a shared runner `cbf026f`, tests regrouped into
  `tests/mcp_e2e/` `9fe5843`, persistence path-scrubbing fixed for shell
  commands `879dfc0`, for tool results `86905ae` and for tool arguments
  `913d94e`, `$HOME` pinned in the MCP E2E tests `81d31e2`, `listed_files` /
  `named_statuses` extractors and a `superset` result match `2c85892` `ecde93d`,
  `output_dir` kept in trajectories (`KEY_ARG_NAMES`) and the `kpoint_grid` /
  `categorized_files` / `categorized_paths` extractors `826c00b`.
- Verification: every task passed B1–B4 on AWS Linux amd64 with both Claude Code
  (`claude-opus-5-5`) and Codex CLI (`gpt-5.6-sol`, effort medium) with every
  verifier check PASS, and at full local score except `build123d_plate_measure`
  on Codex b1 (396/400: it reported the bolt circle's diameter where the bolt
  hole's was asked for, which the prompt now spells out); per-task dates in
  `examples/mcp-e2e-tasks/README.md`, per-server smoke counts in
  `scripts/mcp/e2e/README.md`. Offline coverage is `tests/mcp_e2e/` (1063 tests)
  with the golden snapshot pinning every `verify_one` outcome.

Lessons — evidence and observability:

- Check what the persisted artefacts can show before designing a verifier
  check: a correct result the artefacts cannot show looks exactly like a wrong
  one. Where the evidence is missing, report a coverage gap (WARN), never a
  verdict about the agent.
- `asibench run` destroys evidence two ways — it redacts user-role events (where
  Claude's tool results live) and rewrites host paths to placeholders
  (`<home>`, `<workspace>`, `<run_output_dir>`, `<repo_root>`, `<abs_path>`) —
  and everything it carries must be restored from the trajectory by call id.
  Shell commands were fixed in `879dfc0`, tool results in `86905ae` after a
  returned path made every genuine Codex run fail `tool_correct`, and tool
  *arguments* only in `913d94e`, when the first CAD task's own honest run
  failed `tool_chain` on a scrubbed `import_cad_file(path=…)`. A fix for
  "persistence destroyed X" has to enumerate every X the pipeline carries —
  three rounds for the same root cause. Two corollaries: the trajectory keeps
  only `core.trajectory.KEY_ARG_NAMES`, so that list is the contract for what a
  path check can ever see (Codex kept no MCP arguments at all); and a check must
  compare first and only call a mismatch unobservable when a placeholder caused
  it, otherwise a deliberately scrub-tolerant comparison (rdkit pickles) is
  downgraded to WARN.
- Before the first agent run, check that every path argument a `tool_chain`
  link compares is in `KEY_ARG_NAMES` (qe-mcp's `output_dir` was not, `826c00b`),
  or every honest run is a permanent WARN. A tool that takes a grid as text and
  one that returns it as a list need a canonicalising extractor (`kpoint_grid`),
  not a looser shared `numbers()`.
- A required tool in `e2e_check.json` is a promise every prompt level must make. The
  build123d B4 run built, gated, measured and exported correctly and still failed
  `tool_called`, because only B1–B3 asked for the written STEP to be read back. Put each
  required tool's output in the shared result contract (`reimported_volume_mm3`) instead
  of in level-specific prose, and test prompt-vs-spec coverage offline.
- A test that hard-codes host-like paths is host-dependent: the MCP E2E fixtures
  use `/home/e2e/...`, which the sanitizer rewrites to `<home>/...` when the
  suite runs as that very user — four tests passed in CI and failed on the AWS
  E2E box. Pin `$HOME` in the tests (`81d31e2`) instead of choosing "unlikely"
  literals.
- Compare a tool's report as a superset of its derivable part (`superset`), and
  count what the run really leaves on disk: gpaw writes a text log per SCF, 24
  files where the chain requires 10.
- Build test streams from what the client really shows. A FastMCP tool with a
  return annotation declares an `outputSchema`, so Claude Code passes
  `structuredContent = {"result": …}` instead of the text block; streams built
  from the text block hid that until an AWS run scored 400/400 with every
  provenance check failing. Equally, probe the real event stream before writing a
  parser (Codex item schema, its own `list_mcp_resources*` calls).
- Assert the invariant of a killed process group, not who noticed first:
  cancelling an ORFS run ends make by SIGTERM on one run and by exit 2 (its
  recipe died first) on the next — status and "process gone" are what matter.
  Likewise the openroad session output is PTY text with a racy completion
  sentinel: compare against a direct run and classify only the exact race
  signature as WARN.
- A test fixture standing in for a production code path must call it: six copies
  of a hand-written persistence helper encoded the same blind spot as the code
  under test.

Lessons — agents and prompts:

- Prompts must name the server and tool agent-neutrally, never `mcp__…`. A
  harness-specific name sent the agent looking for ToolSearch, and
  `claude mcp list` then reported no servers because they arrive by
  `--mcp-config`.
- Check which built-in tools a harness gets in the mode MCP forces:
  `--mcp-config` turns on search mode (Claude WebSearch/WebFetch, Codex
  `web_search`) and under `--sandbox none` the shell has network too, so
  "restricted" assumptions do not hold — that is what `no_bypass` is for.
- With a custom gateway the isolated Codex home copies `auth.json` from
  `$CODEX_HOME` but `config.toml` only from the `codex_home` agent-config key.

Lessons — task design:

- Pick cases where the tool's own numerical method makes the answer unique; a
  physically exact quantity proves nothing about provenance. Keep arguments away
  from the server's defaults so that an omitted one changes the result.
- When the reference must not come from the tool's own backend, the sharpness is
  in the method details: fitting basis and isotope masses for a density-fitted
  program, truncation rule and harmonic count for RCWA, seed and library version
  for a conformer.
- Set scorer tolerances from measured margins, with a gap between correct use and
  the plausible procedure errors (calls in the wrong order, default seed, rounded
  values).
- Scorers stay per-artefact: a broken artefact zeroes only the scorers that read
  it, and "the whole instance is zero" belongs to the hard gate. Never tighten a
  comparator shared by every task to make one test fail — choose a difference
  above its detection floor instead.
- When the solver cannot enter a task runtime, carry a measured table (gpaw
  `fa97782` `ecde93d`, quantum_espresso `826c00b`): measure only the dimensions
  the solver depends on, derive the rest with the L1-validated pure functions,
  record the server's own answer for every derived field and assert the
  derivation against it offline. Fix the instance grid *after* measuring — gpaw's
  ecut 350 eV stopped on the force criterion (fmax 0.0495 vs 0.05) and was
  dropped — and set the zero-credit tolerance from
  the measured distance between neighbouring instances (QE prints band edges to
  1 meV, so two instances can differ by one digit and credit ends at half of it).
  Give the measurement script a `--check` that re-measures and compares value for
  value, and run it on every new run host; measure the whole grid before choosing
  what to score (QE's path length turned out constant, its VBM path-independent).
- A discrete ground truth must not sit near a decision boundary, and must not
  depend on anything that is not a function of the instance. gpaw's
  `structure_drift` compares raw Cartesian positions with no minimum-image
  convention, so a denormal Mo y (1e-19) wraps to `+a` and the check flips per
  run (`2ea3e7c`); because verdicts are fail > warn > pass it also moved the
  verdict. Keep such a check out of the reference, choose parameters where it
  cannot reach the answer, and let the generator assert that.
- An L1 reference that reimplements an upstream formula reproduces its bugs: the
  smoke's own drift used the same naive formula, agreed with the server in all
  14 runs and could never flag it. L1 green does not mean a quantity is
  derivable.
- Ask for artefacts the tool replies do not already contain (gpaw's figures exist
  only on disk), and gate only the schema, so an agent that drove the chain but
  could not find the server's directory loses those points, not the instance.

Lessons — smoke tests:

- Probe every tool over stdio before designing tasks: docstrings promise fields
  and behaviour the code does not deliver, and L0 can pass with the backend
  absent (psi4 imports it lazily).
- Classify a deliberately probed defect tri-state — PASS for the correct answer,
  WARN only when the output matches the recognised defect exactly, FAIL for
  anything else — so a changed upstream cannot hide behind a WARN.
- A crash probe must not use the FAIL-on-error call wrapper, since any step can
  be the one that dies; tolerances must be absolute rather than scaled by the
  value; and a defect that depends on scheduling order needs repeated probes (12
  calls before `batch_map`'s `fail_fast` race showed up reliably).
- A tool that computes for minutes needs its own `tools/call` timeout: the
  client default of 300 s turned a correct `run_verified_workflow` result into a
  FAIL on a loaded host (gpaw L1, 22cd6b1). Declare `Smoke.call_timeout`, print
  each step before it starts and record `seconds_by_step` in the report —
  otherwise a 30-minute smoke is indistinguishable from a hung one.
- A reference for a DFT server can be the same binary run outside the server
  from our own input (QE: only the documented physics, our own parser, compared
  to the printed digit); prove it discriminates with one mutation (`degauss`
  0.01 FAILed all twelve DFT checks). Read the parser, not the docstring:
  `re.search` on a multi-step output returns the first step (QE D11). Size the
  workload so the whole smoke fits in one sandbox command (QE: 62 s).
- Re-run an order-dependent upstream scan in the host's own order and require an
  exact match, and compare with the intended result separately: "the server is
  consistent" (FAIL if not) stays apart from "the defect bit here" (QE D1: which
  SG15 file an element gets follows `glob` order — 43 of 69 elements stale on the
  VM, 33 on amd64, Si on the newest on both).
- Pin `mcp` below 2 for any server importing `mcp.server.fastmcp` (2.x leaves a
  stub that raises; rdkit and QE). A conda `qe` openmpi build exec'd directly with
  one process needs no `OMPI_MCA_*`.
- Reference values from the same library and conda lock agree to ~1e-10 eV
  across aarch64 and amd64 (GPAW plane-wave DFT), so cross-platform drift is not
  what a ground truth has to tolerate — upstream *releases* are (2-3 meV between
  gpaw 25.7 and 26.7). QE 7.5 in two different conda builds was bit-identical.

Lessons — process:

- LiteLLM's Anthropic-to-Responses adapter can flatten `thinking` into text and
  discard `redacted_thinking`, reasoning IDs, and encrypted content even when
  the wire API supports those fields. The lossless path added in `5012c87`
  therefore uses an explicit opt-in bridge with execution-keyed, conversation-
  bound replay envelopes and rejects unknown or unverifiable state before the
  upstream call; compatibility translation must never imply semantic parity.
- Hydrology closure scoring must use one consistent post-step interval. The
  seed31415 `water_table.csv` day-0 row is already after the first update, so
  pairing it with pre-step `theta_init` and day-0 fluxes silently mixes ranges.
  Use row 0 through the final state and accumulate fluxes from day 1; validate
  both datum-shift invariance and a deliberately drifting storage series.

- The golden snapshot pins only the paths the fixtures exercise, so check that a
  branch is covered before relying on it, keep the file byte-identical through
  pure refactors, and never let a test behind `importorskip` feed it. Errors from
  an autouse fixture's teardown are reported as ERROR, not FAILED.
- For a refactor of scripts that only run on a remote host, an AST comparison of
  same-named functions against `git show HEAD:` plus a per-check status diff of
  old and new reports is a cheap and complete parity check.
- After delegating work, grep that the new code is actually reached: a sub-agent
  left `parse_spec` unwired and the suite stayed green.
- Traps that cost a round each: `\b--with\b` never matches (no word boundary
  between a space and `-`); modules loaded with `spec_from_file_location` must be
  in `sys.modules` before `exec_module` or dataclasses break on Python 3.14;
  `AGENTS.md` must stay byte-identical to `CLAUDE.md`
  (`tests/test_ci_workflow.py`).
- Diagnose with reads before re-runs: four rounds on the gpaw drift (run
  directories, the two CIFs, upstream source, a fresh-process `verify_run` on two
  run ids) cost no compute, and the first plausible story (an inherited user-site
  ASE) was wrong. In the VM, never `tail` a `git checkout`: without the delete
  permission it half-fails and leaves the old branch's files under the new HEAD.
- When the VM cannot commit and the base branch moves, develop in a scratch clone
  rebased with a throwaway identity and resolve append-only conflicts (PROGRESS,
  README) by keeping both sides; keep scratch directories under the session home,
  since `/tmp/...` can belong to another session's user.

## 2026-10-03: One upstream checkout shared by several manifest ids

- One repository exposing several tool faces (the ToolUniverse SMCP servers) was
  installed once per manifest id: a 689 MB virtualenv and a 19 MB checkout per
  tool face. `cbeb771` adds an optional `checkout` key, so a group installs into
  `<root>/<checkout>` while each id keeps its own `<id>.mcp.json` whose MCP server
  name is still the id — `mcp__<id>__<tool>` and the verifier golden snapshot are
  untouched. arxiv moved to `~/mcp/tooluniverse` and its smoke still reports
  16 / 8 / 0 (amd64, 2026-10-03), so the move changes nothing observable.
- A group must declare the same repository, revision, python, install mode and
  install fields, and its name must not be another manifest id;
  `host_requirements` is deliberately not part of that check, since it gates the
  id being installed rather than the directory's contents.
- "Installing the second id of a group is idempotent" only holds for
  `uv-sync-frozen`: `uv-pip-pinned` runs `uv venv --clear` and `conda-explicit`
  removes the prefix, so there the second id rebuilds the venv. The docs say so.
- Splitting this across two commits (manifest first, `setup.py` second) breaks
  bisect: `load_manifest` rejects the unknown `checkout` key at collection time
  and the whole `tests/mcp_e2e` suite errors out. Keep a new manifest key and its
  validator in one commit.

## 2026-10-03: alphafold_db and ncbi smokes (L1) on the shared ToolUniverse checkout

- Two more tool faces of the ToolUniverse pin (`33ea0be`), so both manifest
  entries only declare `checkout: "tooluniverse"`: no clone, no second venv.
  Measured on AWS amd64: `alphafold_db` 16 / 7 / 0, `ncbi` 13 / 5 / 0.
- A networked API with no date window to pin needs immutable identifiers plus
  recomputation: compare the payload field by field with a raw query of the same
  endpoint made by the smoke (internal consistency alone passes a stale payload),
  recompute pLDDT from the model file's CA B-factors, recompute MUTAGEN values
  from the AlphaMissense CSV the annotation links to, and address NCBI proteins
  by GI number. Everything that moves with a model or annotation version is
  reported, not asserted.
- Rules this run added (all in CLAUDE.md or the module docstrings): `unwrap` must
  treat the runner's `{"_isError": True}` sentinel as an error, otherwise a server
  that *starts* validating input is reported FAIL; every "upstream should reject
  this" probe needs `check_rejected(..., on_accept=…)` so an upstream improvement
  lands as WARN; an empty E-utilities result set is a legitimate "no hits", not
  "invalid input accepted"; a reference the smoke cannot parse is its own `
  [reference]` FAIL with the dependent comparisons skipped, never a value compared
  against `None`; and an in-band error may only be a WARN when its message
  matches the documented empty state (an HTTP 500 is a FAIL).
- Traps that cost a round each: the model file carries two decimals and truncates,
  so a recomputed pLDDT mean needs a ~0.02 tolerance (P04637: 75.0501 vs a
  reported 75.06) and a residue at a bin edge is a WARN; `esummary`
  `chrstart/chrstop` are 0-based with `start > stop` for the minus strand while
  `gene_table` is 1-based; an isoform model carries the isoform accession
  (`P04637-2`), so asserting the base accession accuses the server; `esummary`
  reports an unusable id in a *third* shape (top-level `error`, empty `uids`);
  and `efetch db=gene retmode=xml` is 34 MB for TP53 — use `rettype=gene_table`.
- A stub-server dry run cannot model the client: it predicted a WARN for
  `auto_query_params` overwriting a caller's `type`, but FastMCP rejects
  undeclared arguments, so over MCP that defect is unreachable and the real run
  PASSed. Only a tri-state check survived the difference.

## 2026-10-07: ncbi_gene_protein_card (L2) and the json_scalars extractor

- Framework: `json_scalars` (+ `canon_scalar`) in `e2e_verify/extractors.py`.
  A REST wrapper keys its record by the identifier that was requested
  (`data.result.<uid>.slen`), so no static dotted path reaches it, and the
  values are identifiers, which `Selector.key` cannot read at all (it goes
  through `numbers()`). One generic extractor plus `match: "member"` covers
  every such field; the call-level checks still use plain paths
  (`data.esearchresult.idlist`, `data.result.uids` — digit strings that
  `numbers()` accepts).
- `canon` runs on agent-controlled values (an answer file, a tool argument), so
  it must be total: a nested list or an object reads as "no value", never
  raises. The first version did `{canon_scalar(i) for i in value}`, and a
  `result.json` holding `[[5053]]` raised `TypeError` inside `verify_one` —
  which has no per-check guard, so one malformed answer would have killed the
  report for every result in the run.
- A scorer must not be more forgiving than the verifier. Upper-casing
  identifiers in the scorer made `np_000268.1` score 100/100 while
  `answer_from_tool` reported "does not come from the tool", because the
  verifier compares with the tool's own spelling. Both are case-sensitive now;
  numbers stay lenient on both sides (`452` == `"452"`).
- The hard gate stays structural (seven keys, usable types) like the other fake
  tasks: an unversioned accession or an absurd length is a wrong field worth its
  own weight, not a zeroed instance.
- Fixtures must be measured, not written from memory: `PLUS_STRAND_TABLE` in
  `test_smoke_ncbi.py` invented a `(plus strand)` marker, which hid that a live
  plus-strand `gene_table` has **no marker at all** — so `GENE_TABLE_LOCUS`
  silently failed to parse CFTR, SOD1 and HBA1. The orientation now comes from
  the coordinates (`from > to` ⇔ minus, as for the esummary locus) and the
  marker is only cross-checked: the smoke WARNs on a contradiction, the
  generator raises.
- Generation asserts every scored field against a second endpoint (`gene_table`
  for the id/locus, protein FASTA and the gene_table's `annotated AA length`
  for the length, Datasets `v2alpha` as a soft check) and raises instead of
  writing an instance. All five curated cases verified live, ~6.5 s each.
  Honest scope: the GI freezes the protein facts, but the band, the `NC_…`
  version and the symbol query's uniqueness track the current NCBI build, so
  generate right before a run.
- Offline: `tests/mcp_e2e` + `test_ci_workflow` `683 passed / 3 skipped`;
  `golden.json` 129 → 148 entries, none changed or removed.
- AWS 2026-10-07: Claude Code and Codex B1–B4 each 4 × 100 (400/400), verifier 4/4.
- Commits: `e4ad4ff` (gene_table strand), `4e1586c` (task + extractor).

## 2026-10-07: alphafold_isoform_profile (L2)

- All three `alphafold_db` tools on one accession: isoform models → summary →
  per-residue AlphaMissense annotation. The input file **lists the entry ids**
  to rank, so an isoform model AlphaFold DB adds later cannot change the answer;
  nothing model-version dependent (pLDDT, URLs, `latestVersion`, the growing
  `structures` list) enters the reference. Ranking and the count above the
  threshold are derived values the verifier cannot attribute to a call, so only
  the scorer judges them.
- Measured before curating: the canonical model is **not** always the longest
  (BAX, BID, CDKN2A, RAC1 have a longer isoform); some proteins have a tied top
  score (CDK2, GSK3B) or a value exactly at 0.9 (BCL2L1); a model carries four
  length-like fields. Generation asserts all of it (distinct lengths, agreeing
  length fields, unique top, nothing at the threshold, every value == the
  AlphaMissense CSV mean, payload ≤ 40k characters) and raises otherwise.
- A bypass pattern must never match the tool's own payload: the bare
  `-aa-substitutions\.csv` matched `source_url`/`amAnnotationsUrl`, so an agent
  pasting the annotation into a heredoc or script to count residues would have
  been judged a bypass. Bulk AlphaMissense file names and URL literals handed to
  `read_csv`/`urlretrieve` replace it; tests pin a pasted payload as not a FAIL.
- The scorer compares the score to printing precision: the tool already serves
  the rounded mean, so a tolerance would accept values the verifier rejects.
- Size cap is 40k characters, not 60k: besides SMCP's 100k truncation, Claude
  Code replaces an MCP result above ~25k tokens with a file pointer.
- AlphaFold DB's front end rejects some User-Agents with HTTP 403 (`probe/1`);
  the generator's `asibench-mcp-e2e-generate/1` passes.
- Offline: `tests/mcp_e2e` + `test_ci_workflow` `752 passed / 3 skipped`;
  `golden.json` 148 → 171, none changed.
- AWS 2026-10-07: Claude Code and Codex B1–B4 each 4 × 100 (400/400), verifier 4/4.
- Commit: `e7a8ab3`.

## 2026-10-07: atomictoolkit smoke (L1)

- One manifest id (`atomictoolkit`, catalog `ase`) for the catalog's `ase` and
  `pymatgen` entries: same command, same 18 tools. Upstream's `-e .` fails
  `PIN_RE`, so the manifest pins the third-party packages and launches with
  `PYTHONPATH={checkout}/src`.
- All 18 tools covered; 9 are unusable and checked three-state as recognised
  defects (D1 deprecated wrappers, D2 task-required tools) instead of being
  dropped from `expected_tools`. The task-augmented path runs in a second,
  short-lived server (`after` + `session.spawn`) so its BFGS stdout does not
  muddy the main stdout check.
- A created task is `result._meta["modelcontextprotocol.io/task"]`, not
  `result.task`; reading the wrong key sends `taskId: null` and gets `-32602`,
  which looks like a different defect than the real `No active context found.`
- References start from the file the tool wrote (extxyz keeps 8 decimals);
  starting from the ideal builder differs by ~1e-14 eV. The elastic reference is
  a closed-form quadratic fit, not `np.polyfit`.
- ASE's CIF writer needs a binary stream (`BytesIO`); in tests write
  `float(x)!r`, since `repr(np.float64)` is `np.float64(…)`.
- 44 / 31 / 0 in ~5 s on VM aarch64 and AWS amd64. EMT energies bit-identical
  across the two; bulk moduli differ in the last digit (126.9972641411883 vs
  …8824, ~5e-16 relative) → rtol, never exact. A mutated server copy (energy × (1+1e-7),
  translation × 1.001) FAILs, and fixing skin / g(r) turns D4 / D9 into PASS.
- Commit: `1cf155c`.

## 2026-10-07: atomictoolkit_vacancy (L2) and the output_file extractor

- Seven calls of five tools on one fcc metal (Cu Ni Pd Ag Au Pt; Al excluded, its
  first shell leaves the 1.2 x covalent cutoff at +2 %): unit cell → supercell →
  vacancy → two single points, analysis, bulk-modulus fit. The unrelaxed formation
  energy is derived, so only the scorer grades it.
- The survey's "result ↔ result" chain cannot be written: `inputs_from_call`
  always compares a consumer *argument*, and `input_filepath` / `filepath` are not
  `KEY_ARG_NAMES`, so they exist only as `<workspace>/<name>`. Chain them with the
  new `output_file` extractor (the written file's name). An `art_<hex>` id cannot
  be an answer either: `judge_answer` requires `pred == reference`.
- `_judge_link` treated any scrubbed argument as unobservable, so a file-name link
  could only PASS or WARN. `values.link_input_lost` now counts a scrubbed
  argument as lost only if its canonical form still carries a placeholder (bare
  `<abs_path>`); a wrong file name is a FAIL. No existing golden entry changed.
- D10: `operation_kwargs` keys are undocumented and unknown keys are ignored
  (`repeat` silently gives the default 2x2x2): every prompt level names `size` /
  `index`.
- The reference (ASE EMT through extxyz round trips) equals the server bit for bit
  over 41 seeds; `generate --sandbox task` reproduces it. Real-server payloads
  through the verifier: Claude and Codex 6/6 PASS, score 100.
- Offline: `tests/mcp_e2e` + `test_ci_workflow` 1154 passed / 3 skipped; golden + 23 new, none changed.
- AWS 2026-10-07: Claude Code and Codex B1–B4 each 4 × 100 (400/400), verifier 4/4;
  neither CLI made a task-augmented call, so D2 never stalled a run.
- Commit: `803e92f`.

## 2026-10-07: openroad_tiny_floorplan (L2) and the openroad_output extractor

- One interactive session over our own LEF/DEF (4-7 INV/BUF, 1-2 rows, optional
  fan-out net): read_lef/read_def, set_cmd_units, report_design_area (query or
  exec), die box and HPWL printed by the agent's own Tcl over odb,
  grep_session_output for the area line. Closed-form reference, stdlib only; with
  the L1 constants the generator writes the smoke's host-validated TINY_LEF /
  TINY_DEF byte for byte, and 21 seeds read by openroad directly match it with no
  warning.
- This server is an executor, so a correct number proves nothing (the DEF is
  readable). Answers therefore have to be numbers a session command *printed*:
  the new `openroad_output` extractor reads the PTY `output` field (echo line and
  prompts dropped, ODB INFO / `Design area` lines as labelled facts, path tokens
  ignored, `key=value` splits too). Tcl `exec` through `exec`/`query` is a
  `no_bypass` FAIL — upstream lets it run shell commands.
- The first AWS B3 run was a false FAIL: the agent printed `die_w=13000` /
  `hpwl_total=35200`, and the extractor only split on whitespace. An agent's own
  print format is not ours to fix, so it now splits on `=`, `:` and `,` (new
  test_verify_values case and a replayed B3 scenario; golden +1, none changed).
- Offline: `tests/mcp_e2e` + `test_ci_workflow` 1258 passed / 3 skipped; golden + 26 new.
- AWS 2026-10-07: precheck 0 FAIL (21 direct seeds, the B1 sequence through the
  real server, multi-line Tcl via exec, cwd clean); Claude Code and Codex B1-B4
  each 4 × 100 (400/400), verifier 4/4.
- Commits: L1 `c396ccc`, `24fa71c`; L2 `54bf973`, `key=value` fix `5e4ef51`.

## 2026-10-14: Prepare PyPI 0.2.0 release

- Problem: PyPI 0.1.6 predates 55 repository commits, including parallel local
  scoring, evaluator/runtime fixes, model-call evidence, Responses protocol
  repairs, and task-level Docker services.
- Resolution: prepare a minor release with package metadata, runtime version,
  lockfile, and version assertion synchronized at 0.2.0; document upgrading and
  the version synchronization checklist. Publish through the existing GitHub
  Release workflow after required CI passes.
- Verification: baseline Python 3.12 and updated Python 3.11 locked offline
  suites each passed 3784 tests, with 8 skipped and 24 deselected. Wheel and
  sdist passed strict Twine validation and public-boundary inspection. A clean
  Python 3.11 wheel installation passed both CLI help/version checks and matched
  package metadata with runtime version 0.2.0.
- Prevention: validate runtime and distribution versions together, inspect both
  public artifacts, and wait for required CI before creating the release tag.
- Version bump commit: `679f91663f1ed6ab059a24bf00bfcbb8188919a9`.

## 2026-10-14 — BenchFlow / Harbor handoff after server retirement

- Problem: integration knowledge lived in ignored local stage notes that still
  referred to a retired personal server, credentials, images, and job artifacts.
- Resolution: add standalone Chinese handoffs in `docs/handoff/benchflow.md`
  and `docs/handoff/harbor.md`, with branch identities, historical evidence
  limits, rebuilding steps, outstanding work, and explicit resource retirement.
- Findings: Harbor modules remain on `feat/harbor-verify`, absent from main;
  BenchFlow native integration is in the personal fork branch `feat/asi-bench`.
  Its parity CLI remains a stub despite historical manual comparisons.
- Verification: before/after focused tests passed: BenchFlow adapter 67, ASI
  manifest bridge 14, Harbor branch 20. Markdown fences, local links, retirement
  notices, and whitespace checks passed. No live model, Docker, or full suite
  validation was performed for this documentation-only change.
- Prevention: preserve integration code in team-controlled repositories; treat
  historical summaries as context and rebuild evidence on team infrastructure.
  Do not merge feature implementation merely to publish handoff documents.
- Handoff documentation commit: `1a8ca3f`.

## 2026-10-18 — Explicit MCP in OS sandbox

- Code commit: `6c52f6e` (task branch `task-mcp-os-20261018`).
- Problem: explicit MCP was globally rejected by OS execution and implicitly
  enabled built-in web tools, blocking restricted formal author verification.
- Resolution: explicit image-local stdio or internal task-service MCP,
  container-local initialize/tools/list preflight, private per-run configuration
  staging and credential env references, independent web-tool policy,
  difficulty-check support, and per-result instance/service image provenance.
  Lifecycle cleanup reuses OSSandbox rather than a second Docker controller.
- Verification: full offline suite 3,848 passed, 15 skipped, 24 deselected;
  final MCP boundary suite 30 passed; opt-in Docker protocol suite 7 passed
  (stdio/HTTP in both adapter formats, failure/timeout cleanup, actual Codex
  CLI configuration parsing). Wheel and sdist build succeeded.
- Limits: Docker clients use a deterministic protocol stand-in, not live model
  calls; none of the 13 scientific backends were installed or recertified.
  Remote authenticated MCP, external sidecar egress allowlists and GUI/licensed
  deployment remain unsupported. Same-instance stdio shares the agent trust
  boundary; a clean environment must never be described as independent network
  or filesystem isolation.
- Prevention: keep explicit deployment capability checks, preserve host-only
  rejection, and run Docker protocol integration in CI. The worktree is retained
  for user review; main integration requires explicit user confirmation.

## 2026-10-20 — Validate real material MCP deployments

- Code commit: `de45456` (task branch `task-materials-mcp-integration`).
- Problem: protocol-only responses hid failed model loads, missing MatterGen
  source resources/PyG extensions, MatterSim's unsupported auto device, and
  scientific-library stdout corrupting JSON-RPC.
- Resolution: validate and execute pinned upstream source bootstrap, select
  locked cu126 extras, resolve auto to CPU/CUDA, isolate native/Python stdout,
  and reject business-error responses in smoke checks. Compare real potential
  predictions against direct official ASE calculators in a separate process;
  generate a single MatterGen batch and parse the resulting CIF.
- Verification: offline MCP E2E suite 1268 passed, 6 skipped. Real CPU smoke:
  CHGNet 16 PASS, MACE 15 PASS, MatterSim 10 PASS/2 WARN (invalid-input errors
  in-band), MatterGen 9 PASS including full 1000-step generation using the final
  installer config. Energy/force/stress maximum absolute errors were all zero
  for the tested Si2 structure. Default MatterSim auto and two BFGS steps also
  succeeded. All four services kept stdout pure JSON-RPC.
- Limits: no agent L2, Docker OS image, GPU, all-checkpoint or general scientific
  accuracy certification. MatterGen CIF parsing does not establish stability or
  exact conditioning compliance. Evidence and Chinese report are retained in
  the companion artifact workspace under materials-mcp-validation-20261020.
- Prevention: require real checkpoint flags and inspect scientific payloads;
  never label skipped generation or in-band model errors as working integration.
  Task work remains unmerged and unpushed pending user authorization.


### 2026-10-20 — Codex MCP long-call timeouts

- Code commit: `96529d7`. Codex defaults to a 60-second MCP tool timeout,
  which interrupts CPU MatterGen generation; the portable parser previously
  rejected its native per-server setting.
- Accept strictly positive integer `tool_timeout_sec`, retain it in host TOML
  and OS overrides, and reject this Codex-specific setting for Claude configs.
  Document both per-call and overall task/agent timeouts.
- Verification: reproducer failed before the fix; MCP config, OS sandbox and
  MCP E2E regressions passed: 1317 passed, 6 skipped. Live Docker/agent evidence
  is recorded separately in the companion artifact workspace.
- Prevention: initialize/tools/list success alone does not validate scientific
  calls; allow actual CPU computation time and inspect returned payloads.

### 2026-10-20 — Real Codex agents in Docker OS sandbox

- Code commit: `96529d7`; regression evidence commit: `32ac542`.
- Verified all four materials MCPs with actual Codex CLI 0.162.1,
  gpt-6.1-sol (medium), CodexCLIAdapter.solve and OSSandbox. Image identity:
  `sha256:f66d9cfdeaa473a8cd12673fd407694676446cc96b94344e6aefc088ed818635`.
  CPU-only instance deployment, independent containers, restricted tool mode.
- CHGNet, MACE and MatterSim predictions match independent official ASE
  subprocess references for Si2: energy/force/stress max absolute error zero.
  MatterSim uses default model/device. MatterGen completed one generation in
  1002.3 seconds; tool arguments/results and generated files verified, and an
  independent pymatgen process parsed its finite 12-site Li4Cl8 CIF.
- Limits: Li-Zr-Cl conditioning did not yield Zr; no claim of exact condition
  compliance or stability. This tests real adapter/sandbox execution, not full
  generate/run/score CLI orchestration. No GPU or all-model certification.
- Prevention: finish image export/unpack before launching parallel tests;
  exclude interrupted infrastructure attempts from MCP business verdicts.
  Keep credentials local and ignored, and inspect actual MCP business returns.
  All test containers cleaned up. Evidence/report are in companion artifact
  workspace materials-mcp-agent-os-20261020. Main remains unmodified; no push.

### 2026-10-22 — FEniCSx and Gmsh Python-library MCP adapters

- Code commit: `5f96511`. Added a constrained Gmsh MCP adapter and manifest entry
  using `gmsh==4.15.2`, a pinned upstream checkout, workspace-only MSH output,
  and a dedicated L0/L1 smoke. Added a FEniCSx MCP entrypoint with bounded
  manufactured Poisson solving and a pinned DOLFINx image recipe.
- Verification: focused offline checks passed (108 passed before final
  documentation changes). Gmsh installer and protocol handshake worked; real
  tool calls exposed missing `libGLU.so.1`, now an explicit host requirement
  and image Dockerfile dependency. FEniCSx was not run because no DOLFINx/
  PETSc/MPI image is installed locally.
- Limits: FEniCSx is image-based rather than a normal PyPI install; its real
  solve still requires a Docker build and agent/OS validation. The sample
  images are pinned for linux/amd64 and need an arm64 variant if required.
- Prevention: never call a Python scientific package integrated from a
  successful pip install alone; run native imports and business calls, and
  record system shared-library requirements.

### 2026-10-23 — Real FEniCSx/Gmsh Docker business validation

- Code commit: `3849924`. Initial real stdio runs reproduced native-loader
  failures in Gmsh and missing `dolfinx.fem.petsc` in FEniCSx; handshake success
  had not established usability. Added all wheel-linked GL/X11/OpenMP libraries,
  build-time Gmsh import, worker-safe serialized Gmsh initialization, quiet
  native output, saved-file inventory, mesh budget and output suffix checks.
- FEniCSx now imports LinearProblem explicitly, supplies the required DOLFINx
  0.11 PETSc prefix/options, checks convergence and reports actual versions.
  Degree-2 XDMF exports linear interpolation explicitly; sibling HDF5 paths
  are checked before opening files.
- Verification: red Docker regressions failed on original images. Final
  opt-in tests: 4 passed. MCP suite: 1298 passed, 6 skipped. Independent MSH
  parser verified 143 nodes, 387 tetrahedra, unit total volume; independently
  assembled PETSc references matched all three solves (8/16 degree 1 and
  8 degree 2), with residuals below 8e-15. XDMF/HDF5 datasets were read and
  checked against the analytic nodal solution. Invalid inputs, symlink escape,
  repeated calls and pure JSON-RPC stdout passed without network access.
- Evidence: companion artifact repository `docs/fenicsx-gmsh-validation-20261023.md`
  and `artifacts/fenicsx-gmsh-20261023/`. These are server-image protocol/business
  tests, not full agent OS/run/score certification. Main unchanged; no push.
- Prevention: always test native imports and real scientific outputs inside
  the deployed image; keep opt-in tests separate from mock/offline checks,
  and independently inspect exported data instead of trusting response flags.

### 2026-10-25 — Codex agent + OS sandbox science MCP validation

- Deployment guidance commit: `3fdb103`. Ran actual CodexCLIAdapter.solve +
  OSSandbox with Codex 0.162.1 / gpt-6.1-sol (medium), instance stdio MCP,
  restricted tools, 4 CPU / 8 GiB and fresh per-server task workspaces.
- Initial agent-image attempt failed because Docker created a missing
  /home/agent/.codex mount parent owned by root. Pre-create and chown the
  directory in the custom image; no framework permissions were relaxed.
- Gmsh passed in run-02 (58.5 s). FEniCSx then exposed noexec /tmp: JIT
  libraries in the launcher's temporary HOME could not be mapped. Explicit
  XDG_CACHE_HOME=/home/agent/.cache fixed it; run-03 passed (164.8 s).
  Explicitly supply pinned-image DOLFINx/PETSc library paths in server env,
  because the MCP launcher intentionally clears inherited image environment.
- Verified real mcp_tool_call events and exact arguments, unchanged saved
  business results, MSH hash/positive cell volumes/unit total volume, and
  three exported Poisson solutions against separately assembled PETSc
  references. Reviewed shell calls: no scientific-backend/HTTP bypass.
  Agent completed status alone would have missed the run-02 FEniCSx errors.
- Evidence and executable reproduction scripts live in companion artifact
  repository artifacts/fenicsx-gmsh-agent-os-20261025; report in
  docs/fenicsx-gmsh-agent-os-validation-20261025.md. Credentials are runtime-only;
  no key/config/auth files retained. Test containers and private staging cleaned.
- Limits: direct adapter + OSSandbox execution, not complete generate/run/score,
  HTTP sidecar, arbitrary CAD/PDE or scientific-model certification. Main
  remains b100ade, unchanged; no merge or push.

### 2026-10-26 — Repository-owned ASE / OVITO MCP tools

- Implementation commit: `f2c3a33`. Added scripts/mcp/atomistic with ordinary
  MCP tools/call (6 ASE + 6 OVITO tools), shared bounded workspace I/O,
  a complete exact/hash-checked Python lock, scientific and optional pinned
  Codex Dockerfiles, OS configuration and author documentation. New catalog
  keys ase_native/ovito preserve the pre-existing ase/AtomicToolkit contract.
  Local adapters do not masquerade as third-party clone-manifest entries.
- Scope: cubic fcc/bcc/diamond building and repetition, EMT/LJ energy/forces,
  fixed-cell BFGS; OVITO inspection, PTM, total RDF, DXA and Tachyon PNG.
  First-frame XYZ/extxyz/CIF only. External engines and arbitrary Python
  modifiers are deliberately outside this interface. Non-convergence is
  explicit; CPU runtime and file/atom/input limits are documented.
- Native failure/reproducer: render regression failed with generic Qt
  offscreen and missing Vulkan driver. Installing Mesa software Vulkan and
  using OVITO's ovitoheadless plugin fixed it without a GPU or Xvfb.
  Final Docker tests: 7 passed (all tools, negative/path cases and independent
  references). Related suite: 1400 passed, 10 skipped. Pure JSON-RPC stdout.
- Actual CodexCLIAdapter + OSSandbox run with gpt-6.1-sol medium / CLI 0.162.1
  called all 12 tools successfully in 111.3 s. Exact returned business objects
  matched saved JSON. Independent ASE EMT/optimization reference matched;
  RDF pair-histogram max discrepancy 9.95e-14; perfect Cu108 identified FCC,
  DXA zero segments, decoded 320x240 PNG with matching hash. Reviewed shell
  commands only serialized responses; no scientific-backend bypass.
- The agent recovered from a shell argument-length failure while saving a
  large complete response envelope by writing smaller chunks. All tool
  calls and final scientific artifacts passed independently; do not equate
  normal process exit with tool/business success.
- Evidence/reproduction in companion artifact repo artifacts/ase-ovito-20261026
  and docs/ase-ovito-mcp-integration-20261026.md. No credentials/private config
  files retained; test containers cleaned. Main unchanged; no merge/push.
- Prevention: verify native imports, renderer platform and actual results
  inside the deployment image. Keep direct, agent and full CLI verification
  boundaries explicit; never infer VASP/LAMMPS support from ASE installation.

### 2026-10-27 — Native LAMMPS MCP, stdio and HTTP

- Implementation commit: `ae7b96e`. Repository-owned scripts/mcp/lammps adds
  18 ordinary MCP tools: native scripts, staged/uploaded inputs, asynchronous
  jobs/status/wait/cancel, bounded log/trajectory/file and binary transfers,
  restart inspect/data/dump/continue, and LJ/Cu-EAM/Si-Tersoff single-point,
  CG minimization and NVE/NVT/NPT. Native scripts retain compiled engine
  capability; this is not a universal GPU/HPC or force-field certification.
- Runtime: LAMMPS 2025.7.22.4.0 + MPICH 4.3.2, complete Python hash lock,
  pinned scientific/Codex images, instance and service configs, real HTTP MCP
  healthcheck, catalog and author guide. No third-party clone-manifest fiction.
- Reproducer/fix: wheel initially fails on missing libmpi.so.12. Adding pinned
  MPICH makes lmp work; Python CDLL still requires LD_LIBRARY_PATH=/opt/venv/lib.
  Build checks both the executable and shared-library initialization. Child
  stdin is detached from MCP; stdout is captured separately from JSON-RPC.
- Resource lifecycle: explicit rank/thread counts, concurrent/time/file budgets,
  process-group cancellation and shutdown; interrupted records are never
  certified complete after restart. Native scripts have container privileges;
  path APIs are not a script sandbox. HTTP sidecars require explicit upload
  and download, since they have no agent workspace mount.
- Real tests: 7 passed (4 Docker scenarios, 3 offline). All 18 tools; analytic
  and independent ASE LJ references, independently built native-library
  EAM/Tersoff references, convergence and exhaustion, NVE drift, NVT/NPT,
  two-rank MPI, all restart actions, errors/timeouts/cancel/output budget,
  protocol purity and separate-container HTTP binary transfer.
- Related regression: 1558 passed, 11 skipped, 2 deselected. Actual
  gpt-6.1-sol medium / Codex 0.162.1 through CodexCLIAdapter + OSSandbox:
  instance 140.3s and internal service 150.9s; each 24 successful MCP calls
  covering all 18 tools. Exact saved result objects match observed calls;
  energy/forces match independent reference, NVE drift 3.17e-9 eV, downloaded
  restart bytes match. AST/manual shell review: serialization/base64 save only.
- Evidence/controllers in companion artifact repo artifacts/lammps-20261027;
  report docs/lammps-mcp-integration-20261027.md. Test containers/networks and
  private staging cleaned; runtime-only credentials not retained in evidence.
  No full generate/run/score or broad arbitrary-material certification.
  Main remains 62763e4; no merge/push under this implementation authorization.

## 2026-10-31 — Shared restricted OS network boundary (007752c)

- Problem: only Claude selected model-only by default. Other CLI harnesses
  retained arbitrary egress for API access; host-only adapters ignored OS mode.
- Implementation commit: `007752c`. All built-in OS harnesses share the
  auto/model-only/inherit selector and Docker enforcement/audit. Anthropic
  Messages, OpenAI Chat and Responses use per-attempt fixed-route Unix relays;
  real keys stay on the host, and CLI configs/HOME are created in-container.
- Codex uses HTTP SSE and a generated provider, supports nested local-tool
  namespaces, and rejects hosted retrieval and remote content. MCP staging
  must precede relay command wrapping so Codex -c flags reach Codex itself.
- Direct LLM code gets the same network-none/capability-drop startup check
  without a model socket. Hermes/CodeWhale reject unsupported OS requests.
  Antigravity, Google/Vertex and custom CLI homes fail closed rather than
  silently using open networking. OpenHands requires an image-installed SDK;
  its helper now reports SDK/dependency failures with a nonzero exit.
- Real Codex 0.166.0, pi 0.84.3, OpenCode 1.17.15 and installed Claude use local
  protocol fixtures. Controlled canary is reachable over bridge, unreachable
  from isolated shell/MCP/code, while local answer.txt=42 and API round trips
  work. Final Docker/CLI/MCP suite: 164 passed. Fixtures do not certify paid
  provider availability. Kimi/MiMo/OpenHands have configuration/protocol
  coverage, not real full-harness certification.
- Earlier full suite: 4029 passed, 53 skipped, 24 deselected; final expanded
  suite and branch CI evidence are recorded in the companion artifact repo.
  Wheel/sdist, strict Twine and clean Python 3.11 installation/import/help pass.
- Keep protocol allowlists reviewed: provider-hosted tools can bypass an IP
  boundary through the allowed inference service. Accept only local tools,
  known request/content types and inline attachments; reject nested hosted
  tools, remote conversation references, URL/file-ID sources and redirects.
- Main remains at 09939e8 pending a separate merge approval for this task.

## 2026-10-31 — CHGNet MCP deployment completeness

- Commit `2cdf65a`: the catalog's placeholder paths were mistaken for an installed
  MCP server. Actual AtomisticSkills MatGL server/setup existed, but the prior
  Docker acceptance recipe lived only in the external artifact workspace.
- Added a repository-owned Docker recipe, OS instance config, model revision/hash
  lock and deployment guide. Install the compiler toolchain for upstream source
  dependencies; use a local `/opt/models/...` checkpoint across isolated HOMEs.
- Avoid equating a catalog entry or past acceptance run with a deployable image;
  this is MatGL CHGNet-family, not the original `chgnet` package.
- Validation: offline fresh-HOME Docker/ASE acceptance 4 passed; MCP E2E regression
  1294 passed, 37 skipped. No Codex model agent rerun in this change.

## 2026-11-01 — CMOS scorer ngspice UID/GID (a5c38e0)

- Root-owned TemporaryDirectory mode 0700 prevented the default UID 1000 task
  image user from opening generated netlists and writing measurements. The
  misleading ngspice diagnostic was `probe.cir: No such file or directory`.
- Implementation `a5c38e0` adds only Docker `--user` with the scorer process's
  effective UID/GID in `_run_ngspice_in_task_image`; shared simulation checks
  inherit the fix without changing scoring rules or temporary permissions.
- Reproduced the failure as root, then verified the actual CMOS task image
  (ngspice 44.2) as root and UID 1000. Both read the generated netlist, wrote
  owner-matching OP results and produced a valid `_dc_operating_region_report`
  for a synthetic BSIM4 MOS stage, with matching finite measurements and no
  unknown devices. No reference bundle, model/Judge call or historical output
  was used. Related baseline: 6 passed; regression/public-policy: 29 passed.
- Preserve creator/container identity alignment for owner-only bind mounts;
  do not loosen temporary-directory permissions to work around this mismatch.
- Main remains 73457c4 pending a separate approval for this task.

## 2026-11-01 — Opt-in helper output persistence (a951cc9)

- Max-3-SAT permits optional helper source, binaries, modules and configuration,
  but collecting only declared `solver.py` dropped them before persisted outputs
  reached independent scoring. Implementation `a951cc9` changes exactly two
  production files: the shared collector and Max-3-SAT metadata.
- Default collection remains unchanged. Explicit Boolean
  `output.collect_extra_files: true` adds sorted/deduplicated workspace-relative
  regular files without introducing helper requirements or changing scoring.
  Reject symlinks (including parents), escapes and special files; exclude
  framework/instance inputs and caches from supplemental collection. Declared
  outputs retain precedence over extra-file exclusions and must be safe files.
- Baseline 421 passed; red reproduction 5 failed / 4 passed; affected suite
  430 passed; collection-specific final run 9 passed; full offline-safe suite
  4059 passed, 54 skipped, 24 deselected. The persistence/staging regression
  deletes the original workspace before running a solver with a nested module,
  JSON configuration and real extensionless executable, preserving execute mode.
  A nested analysis.py still fails the required root entry-point check.
- Avoid extension/name allowlists for optional helpers and test the full
  persistence boundary, rather than testing only files in the live workspace.
  Synthetic tests do not establish a real benchmark score or paid-model run.
- Main remains at 2d3d5eb pending a separate approval for this task.

## 2026-11-10 — accepted v2 public intake

Commit `611b2cc` adds 15 accepted scorer contracts without prompt/GT source. Option-surface replay had depended on a private generator at scoring time; it now consumes a materialized replay reference bundle, retaining weights and thresholds. Exact evaluator helper allowlists and 25 publication/replay checks prevent recurrence. Seed31415 data is prepared outside the public Git repository and requires separate publication.

## 2026-11-05: Machine-precision full-score endpoints

- Fix commit: `ed94de043217d3a49f0f5945c5de1ba065f552a7`.
- Exact-reference scientific scoring could return `99.99999999999999` after
  weighted arithmetic; Harbor then emitted reward `0.9999999999999999`.
- Shared `normalize_task_score` now normalizes only finite full-score endpoint
  tails within `min(1e-12, normalized_maximum * 1e-14)`, retaining raw scorer
  details. Native and Harbor callers use the same behavior.
- Baseline: 124 tests passed. Reproduction: 6 failed / 15 passed before the fix.
  After the fix: 185 related tests passed. Native CLI and real Docker Harbor
  oracle both scored the two affected seed31415 tasks at B1–B4 exactly 100
  (Harbor reward 1); input/reference/scientific scorer bytes were unchanged.
- Evidence and isolated build/run scripts remain in the separate artifacts
  repository, `internal/harbor-oracle/endpoint-precision-20261105/`.
  No main integration, push or HF change was performed.

## 2026-11-14 — Native chip/engineering MCP adapters

- Implementation `311c272` adds repository-owned native jobs for ngspice,
  Icarus Verilog, Verilator, OpenSTA, CalculiX and OpenModelica. `_native`
  catalog IDs preserve existing third-party templates. Engines install during
  image build; instance stdio and private HTTP sidecars share ten MCP tools.
- Native programs have container privileges. File transfer checks do not
  provide a script sandbox; native completion does not certify scientific
  convergence or task validity. Preserve engine stage logs and output artifacts.
- Real offline/native tests compare divider voltage, exhaustive sums, scalar
  timing, uniform elastic displacement and analytic exponential decay. Bad
  input must fail even for engines that return zero on some errors. The first
  OpenSTA synthetic Liberty lacked thresholds; repaired the fixture, not the
  engine/error handling.
- Docker acceptance: 26 passed, including actual OSSandbox instance/HTTP
  preflight, native work, transfer, filesystem separation and cleanup. These
  use protocol clients, not live model agents. Offline-safe suite: 4100 passed,
  73 skipped, 24 deselected. Wheel/sdist build and strict Twine checks pass.
- Synchronize AGENTS.md and CLAUDE.md together. DNS-safe sidecar names use
  hyphens; MCP IDs may use underscores. Keep compiled programs under writable
  workspace job directories rather than the framework's noexec temporary HOME.
- Main is unchanged; this task requires separate user approval for integration.

## 2026-11-16 — Native Claude session checkpoints and selective recovery

- Implementation `b732b84` adds opt-in `run --checkpoint-sessions` and a native
  `asibench resume` command, integrated explicitly with the Claude adapter,
  orchestrator, OS sandbox and model relay. Task/level/instance selection,
  original session UUID, workspace, HOME and portable rootfs snapshots survive
  eligible external faults. No monkey patches or experiment-specific paths.
- Corrected the initial repository boundary error: framework features belong
  here, not in the separate experiment records repository. That repository's
  misplaced extension is withdrawn; production campaign pins remain unchanged.
- Preserve cumulative execution budget and observed token/cost ledgers; unknown
  billed usage/cost remains unknown. OOM, exhausted budgets, unknown kills and
  incomplete sessions cannot be recovered. Checkpoints are private and excluded
  from standard submission bundles; processes and tmpfs are not restored.
- Baseline: 4112 passed, 73 skipped, 24 deselected. Final full offline suite:
  4129 passed, 74 skipped, 24 deselected. Focused policy/privacy and
  real Claude 2.1.310/Docker acceptance: 45 passed. Final Docker acceptance also
  passes on the committed implementation: native run -> local fake API403 ->
  credential-free dry-run -> original session/rootfs/workspace continuation ->
  independent score100, plus a hard timeout. No real provider calls were made.
- Wheel/sdist build, strict Twine metadata checks and clean wheel CLI installation
  pass. Keep recovery claims after dispatch crashes for audit; never replay a
  checkpoint whose continuation may have already consumed model budget.

## 2026-11-17 — Accepted task source import

Commit `29205c5555cecf9bf25211bdbc1b737a13cd0a7f` imports five complete task uploads from the six-task batch;
the RNA archive is truncated inside a data asset, so importing that task from
a recovered partial ZIP would hide missing inputs. It remains pending.

QP's author self-check read a generator and private reference program at score
time; the integrated scorer now always executes the submitted solver offline
against pre-materialized problems. Latent/Ising use the structured submission
runner to distinguish infrastructure errors from submission errors. Reference
programs remain outside public source/seed31415 artifacts. New regression tests
cover those boundaries; reference compatibility passed, with Docker image/input
mount evidence retained in the document repository's November 17 logs.

## 2026-11-17 — RNA source re-upload completed

Commit `df84a53c1f467631f9da92af92b77f94189a4359` completes all six task imports using the intact 84,062,628-byte
RNA archive (36 ZIP members with passing CRC); the previous truncated upload
remains archived unchanged in the documentation repository. All chunk/assembled
asset hashes and empirical anchors passed generation. The original fixed
measured-data split is retained: harness seed31415 is not an independent split.

Public task files contain contracts/scorer and declared `runtime.txt` only.
Chunk assets stay private; private source provenance is omitted from the HF
numerical-reference payload. RNA's scientific reference scored 100/100; a
public-input-only training-mean script passed real offline Docker replay with
max absolute prediction difference 0, recorded image identity and only public
input mounts. This checks scorer/runtime compatibility, not model difficulty.
Public targeted tests: 61 passed; private targeted tests: 37 passed.

## 2026-11-20 — Accepted affine sl(4) task source import

The `math.sl4_affine_singular_vector` accepted upload is staged with only
`task_meta.yaml`, scoring-only `task_eval.yaml`, and `custom_scorer.py` in the
public task tree. The scorer's exact reference contract validates the 52-term
singular vector, two-dimensional Zhu polynomial space, and sixteen category-O
lines. The seed31415 instance and its public numerical certificate are prepared
outside the Git tree. No Wolfram license run or model difficulty evaluation was
performed.
