# DyaPlex Lite comparison on Kian

The [one-page scorecard](scorecard.pdf) compares Akshaj’s DyaPlex Lite, Rishabh’s DyaPlex head-face model, and motion from the recorded person. All three use Kian’s simulator. The evaluation covers six 30-second clips from three conversations.

This evaluation used Akshaj’s Lite checkpoint. His full DyaPlex checkpoint was outside this evaluation.

## Results

Speaking. Jaw-to-voice r averaged 0.06 for Rishabh and 0.16 for Lite. Lite scored higher in 4 of 6 roles. The recorded-person reference averaged 0.29.
Listening. Average yaw/pitch speed was 11.3°/s for Rishabh, 9.5°/s for Lite, and 9.1°/s for the recorded person. Read speed alongside movement range and the videos.

| Phase | Kian measurement | Recorded person | Rishabh | Akshaj Lite |
| --- | --- | ---: | ---: | ---: |
| Speaking | Jaw-to-voice correlation | 0.29 | 0.06 | 0.16 |
| Speaking | Jaw-to-person correlation | — | 0.19 | 0.44 |
| Speaking | Jaw range (°) | 11.2 | 9.3 | 12.8 |
| Speaking | Lip actuator range (mm) | 4.99 | 3.83 | 3.46 |
| Listening | Head speed (°/s) | 9.1 | 11.3 | 9.5 |
| Listening | Head movement range (°) | 10.6 | 11.2 | 10.4 |
| Listening | Gaze movement range (°) | 16.0 | 12.4 | 9.8 |
| Listening | Brow movement range (°) | 1.0 | 1.2 | 0.7 |
| Listening | Lid movement range (°) | 32.4 | 30.4 | 14.8 |
| Listening | Head-to-person correlation | — | -0.27 | 0.21 |

## Clips

| Clip | Scored speaker | Partner | Recording start |
| --- | --- | --- | ---: |
| S0062_P0092 | P0092 | P0093 | 20 s |
| S0062_P0093 | P0093 | P0092 | 20 s |
| S0589_P0742 | P0742 | P0743 | 100 s |
| S0589_P0743 | P0743 | P0742 | 100 s |
| S0896_P0977 | P0977 | P0999 | 95 s |
| S0896_P0999 | P0999 | P0977 | 95 s |

The highlight reel takes one 14-second excerpt from each conversation. Excerpts maximize the shorter of the speaking and listening periods using the source annotations. The full clips and the metrics cover both roles of every conversation.

## Method

- The three conversations come from the official Seamless Interaction test split used in Rishabh’s frozen evaluation. Akshaj’s original training manifest was unavailable, so Lite’s exact training overlap could not be independently checked.
- The audio and partner movement come from the same recordings. Rishabh uses cached PersonaPlex states and precomputed partner tokens. Lite uses the original HuBERT generator and partner head, gaze, and signed facial features reconstructed from the prepared source tracks. The Lite warm-up starts within one 10 Hz token of Rishabh’s warm-up. Their exported playback audio matched byte for byte across all six roles.
- Rishabh’s saved rollouts match the step-8000 checkpoint by SHA-256. His normal head and gaze smoothing is present. Lite uses the transferred tokenizer and motion weights, with its generator defaults including seed 0, temperature 0.9, and top-k 50. Lite’s optional demo recentering is excluded. The benchmark measures the models’ recorded-input motion generation under their respective settings.
- Both models and the recorded reference use the same full-face Kian simulation on a 60 Hz command clock, with 25 fps video. Metrics use realized Kian actuators. Speaking means only the scored speaker is active. Listening means only the partner is active. Invalid tracking frames are excluded. See the [per-clip metrics](per-clip-metrics.csv) and the [unweighted averages across the six roles](aggregate-metrics.csv).
- Movement ranges are the 5th to 95th percentiles. Lip range measures six lip actuators, and jaw-to-voice correlation measures zero-lag RMS envelope tracking. Listening scores describe movement timing and amplitude. Perceived naturalness can be reviewed in the clips.
- Some source head-tracking frames contain abrupt motions, and all clips come from three conversations. The numbers summarize this suite and one random seed for each model.

[Results JSON](results.json) contains the exact highlight windows, the numerical results, and checkpoint fingerprints.

## Dataset credit

The reference motion and speech come from Meta’s Seamless Interaction dataset. [Seamless Interaction dataset](https://huggingface.co/datasets/facebook/seamless-interaction) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
