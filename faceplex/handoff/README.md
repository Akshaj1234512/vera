# FacePlex agent handoff

Rishabh leads an independent replication of FacePlex v2 on Kian’s existing 27-actuator full-face MuJoCo rig. The target is the complete architecture with frozen PersonaPlex, run-ahead speech prediction, semantic behavior routing, and flow-matching motion generation in FLAME space. Keep the FLAME-to-actuator adaptor separate so another head can reuse the trained model. Offline replay and real-time streaming both use prerecorded speech. Streaming may only consume user audio as it becomes due.

Speech motion must show mouth shapes timed to what is being said. Evaluate visible lip closure, changes in lip shape, and transitions between sounds alongside jaw movement. Use the hand-timed [“Oh my gosh” comparison](../outputs/phase1/articulation/oh-my-gosh.mp4) as the first reference for Kian’s rig.

## Working together

- Claude Code and Codex follow the same instructions and use this folder as their shared record. Read this brief, [DECISIONS.md](DECISIONS.md), and the latest [WORK_LOG.md](WORK_LOG.md) entries before each task. Use the `rishabh-faceplex` branch and keep changes within the approved scope.
- Rishabh approves each task and decides implementation and workflow questions. Ask him when a decision needs his input, even with full workspace access. Run the commands needed for the approved work without asking about each one. At the end of the assigned task, stop and wait for the next instruction.
- Add each approved project decision to [DECISIONS.md](DECISIONS.md) with its date, rationale, and source of approval. Record standing instructions and anything Rishabh asks you to pass to the other agent here or in the decision log. Keep proposals clearly marked as awaiting approval.
- Append a dated [WORK_LOG.md](WORK_LOG.md) entry under your agent name after each task. Include what changed and how it works, touched files, a manual run command, verification, artifact paths, limitations or paper deviations, and anything the next agent needs to know. Refer back to existing decisions instead of duplicating them. Keep entries concise and preserve earlier entries.
- Reuse existing implementations and verify the assigned change with the minimum meaningful check. Record deviations from the paper. Seek approval before expensive GPU jobs or large downloads. Put large datasets, checkpoints, environments, and outputs in their appropriate locations on the server’s data disk. Small files can stay in their normal locations. When a task changes facial motion, save a visualization using Kian’s full-face simulator.

## Simulator setup

The server checkout is `~/vera` (`/media/Data/vera/rthakur`). The Mac checkout is expected at `~/Github/VERA`. From the repository root, set up the environment on a machine with Python’s `venv` and `pip` available:

```bash
python3 -m venv faceplex/.venv
faceplex/.venv/bin/python -m pip install -r faceplex/requirements.txt
```

The server environment is already installed. Build and validate the model with:

```bash
faceplex/.venv/bin/python faceplex/simulator/tools/add_face_bones.py
faceplex/.venv/bin/python faceplex/simulator/demo.py --headless
```

The builder creates `faceplex/simulator/head_full.xml` and the two full-face skins. The demo uses that model by default and exercises all 27 controls. On macOS, launch it with:

```bash
faceplex/.venv/bin/mjpython faceplex/simulator/demo.py --demo
```

On Linux with an active graphical display, use `faceplex/.venv/bin/python` in place of `mjpython`. Omit `--demo` to move the actuators individually in the viewer’s Control panel.

[Watch Kian’s recorded full-face demo](../outputs/kian-full-face-demo.mp4).

For Phase 1 controls, trajectories, and recordings, see the [visualization commands](../simulator/README.md).

For the Phase 2 UniLS-Talk pilot, see the [real motion format, frozen splits, and preparation commands](../real_motion/README.md).

Use the Kian model’s native actuator conventions for retargeting. For example, positive lower-lip slide commands move downward in Kian’s head.

For the Phase 10A data gates, training pilot and Mac review commands, see [training preparation](../training_preparation/README.md).

For the Phase 10A.2 geometry supervision, routing calibration and longer motion pilots, see [refinement](../refinement/README.md).
