# Phase 7.5 acceptance criteria

## FLAME 2020 transfer

Use one fixed neutral identity per subject. Require documented topology or an independently validated correspondence, metric units, and an explicit pose convention. Use held-out geometry with authentic paired speech to approve supervision. An inverse round-trip on known FLAME motion is a numerical control. It only tests fitting within the same basis.

For a pilot training gate, require at least two subjects, with fitting choices fixed before held-out evaluation and at least three utterances per subject. Use independently located visible /m/, /b/ and /p/ closures, their releases, and clear open speech intervals. Require at least two events per phoneme across subjects. Evaluate native geometry first, then the 25 FPS fit on the original clock.

- Median 3D mouth-region RMS fit error at most 1 mm and median absolute central aperture error at most 0.75 mm for each subject.
- At least 90% of labeled clean closures and openings preserved, with closures checked at three lip stations within ±0.5 mm vertically and at most 2 mm depth mismatch. Count excessive overlap and false seals separately.
- Median absolute closure/release timing error at most one 25 FPS frame (40 ms) against independently located reference events, with event count and worst-case error reported. The source audio must have a verified common time origin and no per-condition timing adjustment.
- Check jaw and expression jointly for geometric identifiability. Keep unsupported head, eye, expression or jaw channels masked. Supervise a region selectively only when that region passes on held-out data. Use single-speaker recordings as articulation data with missing partner context explicitly represented. Kian playback is a separate evaluation.

The synthetic inverse control uses preset known parameters, a different identity and trajectories from any real dataset. Its checks are 0.25 mm median whole-mesh RMS error and 0.5 mm median central gap error. Record known jaw error and whether closures survive independently of the mouth loss.

## PLRS

Require numerical parity with the pinned authors' public scorer for identical mesh vertices, waveform and evaluated windows. On the existing 24-second Phase 6 synthetic example, compare the stored alignment, a 400 ms lead, a 400 ms lag and the other speaker's audio. Report both the historical movable energy gate and fixed mesh rows. Check voice gain, frontend sample rates and head/identity preprocessing using two already reviewed real verification excerpts as comparisons. Test timing as recorded without tuning the lag.

A higher PLRS value is insufficient to approve a candidate. Any use as a timing gate would need independently verified articulation that consistently outscores the predeclared shifts and mismatches, with waveform and mesh quality controls.
