# AGENTS.md — `SphereWave` Engineering & Coexistence Rules

1. **Read `BLUEPRINT.md` First:** All experimental stages, baselines, math definitions, and pre-registered **Kill-or-Crown** thresholds live in `BLUEPRINT.md`.
2. **Strict Workspace Isolation & Parallel Safety:**
   - NEVER modify any file inside `C:\Users\karim\ssd_moe` (frozen published Paper #1 repository, DOI `10.5281/zenodo.25641515`). Read-only access to its `models/` checkpoints, `data/packed*/` shards, and `.venv` CUDA Python interpreter (`C:\Users\karim\ssd_moe\.venv\Scripts\python.exe`) is permitted.
   - NEVER touch `C:\Users\karim\OneDrive\Desktop\IRJ` (active `Loomgraph` workspace) until the user explicitly requests Stage 3 `Loomgraph` tool wiring.
   - NEVER run indiscriminate `taskkill` / `Stop-Process` on global `python.exe` or `node.exe` processes.
   - Check `nvidia-smi` before launching GPU jobs to confirm `RTX 5080` (`16 GB`) is idle and not actively running another `Loomgraph` task.
   - Keep cloud spend strictly at **`$0.00`**.
3. **Zero-Curve Technical Integrity ("Kill-or-Crown"):**
   - Verify all arithmetic, tensor shapes, slot budgets (`carrier_slots + spike_slots == target_budget` exact!), and source citations before making any claim.
   - Hold one steady, uncurved verdict against the pre-registered Stage-0 and Stage-1 bars: never move goalposts, never cherry-pick prompts, and charge 100% of compressor execution time and spike tokens to the reported compression ratio and wall-clock latency.
