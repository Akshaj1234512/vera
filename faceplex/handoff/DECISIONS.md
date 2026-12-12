# FacePlex decisions

## 2026-12-11 · Phase 0 · Approved by Rishabh in chat

- Use `faceplex/handoff/` for the shared project brief, decision log, and work log. The two agents use the same files and update them under their own names. Root `AGENTS.md` and `CLAUDE.md` point to these files.
- Consult Rishabh on implementation or workflow decisions regardless of workspace access level. He decides when each new task starts. He clarified that agents should ask follow-up questions about decisions and run the commands needed for approved work without asking about each command.
- Put only large downloads and artifacts on the data disk in the appropriate directory. The server’s `~/vera` checkout points to `/media/Data/vera/rthakur`. Small files can stay in their normal locations.
- Restore the original rig XML, expression demo, and required skin from `main` at `e12689ff7bb7e06f263e99267963112e95933c26`. The three files originate at `ee32c78`. The XML loads `human_head_skin.skn` directly.
- Use MuJoCo 3.3.3 in `faceplex/.venv` for Phase 0 and capture the original demo as an MP4 on a virtual display. Store the recording in `faceplex/outputs/` on the server’s data disk.
- Use a close frontal camera angle for the recording so the mouth, cheeks, brows, and eyelids are visible.
- Commit and push Phase 0 to `origin/rishabh-faceplex`, then pull the branch on the server. The Mac can pull the same branch from GitHub.
- Rishabh also requested that the small Phase 0 MP4 be committed to `rishabh-faceplex` so he can access it from GitHub or a local checkout.
- Rishabh asked to use Samhita’s own head demos and tests as the reference. The recovered manual slider walkthrough is the Phase 0 reference for individual actuator motion.
- Rishabh requested that the recovered walkthrough be committed and pushed to `rishabh-faceplex`.

## 2026-12-11 · Simulator switch · Approved by Rishabh in chat

- Adopt Kian’s existing 27-actuator full-face rig. Its mesh makes jaw articulation visible and provides the independent face controls the project needs. Keep the retargeting adaptor separate from the model.
- Use the existing rig and builder from `6f5b1ef` with only the required source assets under `faceplex/simulator/`. Use MuJoCo 3.17.0 for the generated rig’s neutral keyframe and generate the full-face XML and skins locally.
- Publish the recorded Kian demo on `rishabh-faceplex` so Rishabh can access it from GitHub.
