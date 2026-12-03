# 07 -- Antigravity IDE/CLI + Superpowers + RECALL (v3.1.4) Integration

## 1. How the Three Layers Work Together
| Layer | File / Location | Purpose |
| :--- | :--- | :--- |
| **Antigravity IDE & CLI** | `GEMINI.md` + `clipper/AGENTS.md` | Governs agent behavior, enforces single-job CPU rules, and executes CLI commands. |
| **Superpowers Plugin** | Plan -> Test -> Implement -> Diff | Structures code modifications to `clipper.py` (strictly stdlib-only, TDD-first, never touching `upload.py` without explicit instruction). |
| **RECALL (v3.1.4 Memory Layer)** | `.recall/*.md` + `clipper/style.md` | Preserves editorial preferences, rejection post-mortems, hardware rules, and cross-session state in lightweight Markdown (`< 50 KB`). |

## 2. RECALL Persistent Memory Layout (`.recall/`)
At the start and end of every Antigravity session, your agent reads and updates four structured Markdown files in `.recall/`:
1. **`.recall/MEMORY.md`**: Durable facts (PC hardware limits, YouTube scheduling timezone IST/UTC, framing defaults, active channel niche).
2. **`.recall/DECISIONS.md`**: Append-only architectural and configuration decisions (e.g., why `threads: 3`, why `crop` vs `blur`).
3. **`.recall/REJECTED_PATTERNS.md`**: Root-cause notes whenever you run `clipper.py reject <id>`. Distilled rules are promoted into `clipper/style.md` so future `pick` prompts avoid the same mistake.
4. **`.recall/SESSION_LOG.md`**: Short handoff entry at the end of each work session (what source IDs were processed, which clips await review, any open issues).

## 3. Ready-to-Use Antigravity Prompts

### Prompt 1: Process a Posted Video Using Antigravity (Zero API Cost)
> "Read `GEMINI.md`, `clipper/AGENTS.md`, `clipper/style.md`, and `.recall/MEMORY.md`. Run `clipper.py add` and `clipper.py subs` for `<URL>`, then generate prompt files via `clipper.py pick <id>`. Read each `prompt<N>.txt`, write valid JSON picks to `picks<N>.json`, load them with `--load`, run `clipper.py render`, and summarize `clipper.py status` for my review. Do not run `approve` or `upload.py`."

### Prompt 2: Learn From a Rejected Clip (RECALL Feedback Loop)
> "I rejected clip `<id>` because `<reason, e.g., hook was too vague / needed context from earlier in the video>`. Log this in `.recall/REJECTED_PATTERNS.md` and add a concise bullet rule to `clipper/style.md` so future picks avoid this pattern."

### Prompt 3: Add a New Feature via Superpowers Workflow
> "Read `clipper/README.md`, `clipper/clipper.py`, and `.recall/DECISIONS.md`. Propose a minimal plan for `<feature>`. Write a failing test in `clipper/test_clipper.py` first, implement the smallest standard-library-only change in `clipper.py`, run `python test_clipper.py`, and show me the diff. Do not touch `upload.py`."

### Prompt 4: End-of-Session RECALL Checkpoint
> "Update `.recall/SESSION_LOG.md` with today's processed sources, rendered clip IDs, pending approvals, and any configuration changes."