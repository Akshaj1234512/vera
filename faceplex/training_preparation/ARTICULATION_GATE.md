# Phase 10A articulation gate

Evaluate the new objective on the two original VOCA calibration utterances first. Freeze both objectives before comparing the six original held-out utterances from the two official test speakers.

For timed opening supervision, require each held-out speaker to have median 25 Hz mouth RMS at most 1.5 mm, median center-aperture error at most 1 mm, and at least 90% of the independently located native vowel openings retained. Apply no global recording shift. Check the original clock and known audio shifts against scan apertures. Report sub-frame contacts separately. Mask windows around bilabials whose contact cannot be measured on the common presentation grid.

For coefficient supervision, also require robustness to a weaker oral weight and removal of the temporal jaw penalty. A speech expression channel must have a nontrivial mouth response and a held-out dynamic standard deviation of at least 0.15 coefficient units. Require Spearman correlation at least 0.8 and median absolute sensitivity at most 0.25 coefficient units for both speakers. Jaw needs median objective sensitivity at most 0.015 rad, 90th percentile at most 0.035 rad, and median within-speaker chin correlation at least 0.75. Require geometry to pass again after neutralizing all rejected coefficients. These checks guard against a geometrically accurate fit based on interchangeable or compensating coefficients.

For any eligible training clip, mask frames with excessive mouth error, coefficient disagreement or unresolved bilabial contact. Licensed replay is a review artifact. Native contacts inside 40 ms bins may be logged as auxiliary evidence. A one-frame native closure does not authorize a 40 ms closed target. The primary 25 Hz architecture and cadence stay fixed.

## Separate open-vowel pilot on untouched utterances

If the whole-utterance gate fails, freeze the expression directions stable in that audit and use a new evaluation on six different utterances from the same two official test speakers. Choose the longest suitable utterances from audio and forced-phone intervals only. Calibrate using the two original calibration utterances. Do not approve general continuous articulation based on this narrower protocol.

A target must fall inside an independently audio-aligned vowel after trimming 20 ms from each end, have native central aperture of at least 3 mm, agree across fitting objectives, and preserve the original opening with at most 1 mm center aperture error and at most 1.5 mm mouth-region RMS after neutralizing rejected coordinates. Exclude bilabials within 80 ms and exclude isolated single frames. Require at least 20 eligible frames across at least two of three untouched utterances for each held-out speaker before using that policy on the original calibration clips. A passing result provides selective open-vowel labels, with all other frames, unapproved coefficients, head and gaze masked.
