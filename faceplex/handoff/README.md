# FacePlex agent handoff

Rishabh leads an independent replication of FacePlex v2 on Samhita’s existing 27-actuator MuJoCo head. The target is the complete architecture with frozen PersonaPlex, run-ahead speech prediction, semantic behavior routing, and flow-matching motion generation in FLAME space. Keep the FLAME-to-actuator adaptor separate so another head can reuse the trained model. Offline replay and real-time streaming both use prerecorded speech. Streaming may only consume user audio as it becomes due.

## Working together

- Claude Code and Codex follow the same instructions and use this folder as their shared record. Read this brief, [DECISIONS.md](DECISIONS.md), and the latest [WORK_LOG.md](WORK_LOG.md) entries before each task. Use the `rishabh-faceplex` branch and keep changes within the approved scope.
- Rishabh approves each task and decides implementation and workflow questions. Ask him when a decision needs his input, even with full workspace access. Run the commands needed for the approved work without asking about each one. At the end of the assigned task, stop and wait for the next instruction.
- Add each approved project decision to [DECISIONS.md](DECISIONS.md) with its date, rationale, and source of approval. Record standing instructions and anything Rishabh asks you to pass to the other agent here or in the decision log. Keep proposals clearly marked as awaiting approval.
- Append a dated [WORK_LOG.md](WORK_LOG.md) entry under your agent name after each task. Include what changed and how it works, touched files, a manual run command, verification, artifact paths, limitations or paper deviations, and anything the next agent needs to know. Refer back to existing decisions instead of duplicating them. Keep entries concise and preserve earlier entries.
- Reuse existing implementations and verify the assigned change with the minimum meaningful check. Record deviations from the paper. Seek approval before expensive GPU jobs or large downloads. Put large datasets, checkpoints, environments, and outputs in their appropriate locations on the server’s data disk. Small files can stay in their normal locations. When a task changes facial motion, save a visualization using Samhita’s simulator.

## Phase 0 simulator references

Pull `rishabh-faceplex` to get [Samhita’s original manual slider walkthrough](../../samhita_sim/demo_video.mov). The file was recovered from her commit `ee32c78`. The VERA demo site credits her simulator clip as “27 joints, one at a time.”

The server checkout is `~/vera` (`/media/Data/vera/rthakur`). The Mac checkout is expected at `~/Github/VERA`. The demo runs with Python and MuJoCo from the repository root. On a machine with Python's `venv` and `pip` available, create the environment with:

```bash
python3 -m venv faceplex/.venv
faceplex/.venv/bin/python -m pip install -r faceplex/requirements.txt
```

On macOS, launch the original viewer with:

```bash
faceplex/.venv/bin/mjpython samhita_sim/demo_expressions.py --demo --loop
```

On Linux with an active graphical display, use:

```bash
faceplex/.venv/bin/python samhita_sim/demo_expressions.py --demo --loop
```

Run the same command without `--demo --loop` to move all 27 actuators individually in the viewer’s Control panel. The built-in sequence covers neutral, smile, frown, surprise, squint, and disgust.

Pull `rishabh-faceplex` to get the [short preset recording](../outputs/samhita-original-demo.mp4) in your checkout. Those presets command 12 of the 27 actuators. Use Samhita’s manual walkthrough as the reference for the individual controls.
