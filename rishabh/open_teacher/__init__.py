"""Open-weight teacher motion for the G/R pipeline.

Drop-in alternatives to the scripted stand-in teacher in speech_ai.gr_fixtures,
writing the same teacher NPZ contract (time_s, channels, human, human_valid,
source) so gr-prepare and everything downstream consume them unchanged.

Plan of attack: prove the plumbing with the degenerate `sine` teacher first,
then replace channels one at a time with learned open-model motion
(Audio2Face-3D for jaw/speaking, listener-motion models for neck/listening).
"""
