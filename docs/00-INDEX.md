# Clipper Workflow Documentation Index

Complete documentation and starter workspace for the low-RAM Windows video clipping and publishing system, aligned with **Antigravity IDE & CLI**, **Superpowers**, **RECALL (v3.1.4 memory convention)**, **FFmpeg**, **OpenShot**, and the `clipper/` Python toolkit.

## Hardware & Runtime Baseline
- **OS:** Windows 10/11 (native execution, no Docker Desktop / WSL2 containers)
- **CPU:** Intel Core i5-10300H @ 2.50 GHz (4 cores / 8 threads, Intel UHD 630 Quick Sync)
- **RAM:** 16 GB DDR4-2666 Dual Channel (single-heavy-job execution via `heavy.lock`, `threads: 6`)
- **Storage:** 512 GB Gen 3 NVMe SSD (`min_free_gb: 10`)
- **GPU:** NVIDIA GeForce GTX 1650 4 GB GDDR6 Mobile (50W, `h264_nvenc -preset p4 -rc vbr -cq 21` with `libx264` fallback)

## Document Map
1. **[01-PRD.md](01-PRD.md)** -- Product Requirements Document: goals, non-goals, user stories, functional/non-functional requirements, and acceptance criteria.
2. **[02-SYSTEM-DESIGN.md](02-SYSTEM-DESIGN.md)** -- Detailed System Design: SQLite state machine (`clips.db`), file contracts, caption rendering (`ASS`), framing (`crop` vs `blur`), and safety invariants.
3. **[03-WORKFLOW.md](03-WORKFLOW.md)** -- End-to-End Operational Workflows: VOD pipeline, live-stream segmented pipeline, agentic picking vs. API picking, OpenShot manual override, and human review gates.
4. **[04-ARCHITECTURE.md](04-ARCHITECTURE.md)** -- System Architecture: component boundaries, hardware-constrained execution model, data flow diagrams, and trust boundaries.
5. **[05-AUTOMATION.md](05-AUTOMATION.md)** -- Automation & Scheduling Strategy: safe semi-automated pipelines, Windows Task Scheduler / PowerShell orchestration, locking (`heavy.lock`), and YouTube scheduled publishing.
6. **[06-SETUP-WINDOWS.md](06-SETUP-WINDOWS.md)** -- Windows Installation & Configuration Guide: `winget` dependencies, Python/OAuth setup, `config.json` tuning, and offline self-test verification.
7. **[07-ANTIGRAVITY-RECALL-INTEGRATION.md](07-ANTIGRAVITY-RECALL-INTEGRATION.md)** -- Antigravity IDE/CLI + Superpowers + RECALL (v3.1.4) Integration: persistent memory layout, agent prompts, skill routing, and session handoff rules.
8. **[08-RUNBOOK-AND-TROUBLESHOOTING.md](08-RUNBOOK-AND-TROUBLESHOOTING.md)** -- Operator Runbook & Troubleshooting: stuck uploads (`resolve`), disk space guards, Whisper/subtitle fallbacks, and recovery procedures.