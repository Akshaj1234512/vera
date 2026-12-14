"""Optional physical-head blink control, separate from learned FacePlex motion.

This is an explicit procedural baseline for visible eyelid motion on Kian's
27-actuator head. It does not claim that V3 learned blinks, emotions, or gaze.
"""

import numpy as np


def blink_envelope(frames, fps=25, seed=407, mean_interval_s=5., amplitude=.72):
    """Deterministic eyelid close/open events with variable interblink timing."""
    if frames < 1 or fps < 1 or not 0 < amplitude <= .8 or mean_interval_s < 2:
        raise ValueError("Nonempty frames, positive frame rate, bounded blink settings required")
    rng=np.random.default_rng(seed)
    motion=np.zeros(frames,dtype=np.float64)
    times=[]
    cursor=int(round(rng.uniform(1.,2.6)*fps))
    while cursor < frames:
        # Five to seven 25-Hz frames close and reopen the lids in 200-280 ms.
        width=max(4,int(round(rng.uniform(.19,.27)*fps)))
        phase=np.linspace(0.,1.,width)
        # Faster closing half, slightly slower reopening half.
        shape=np.where(phase<.40,np.sin(np.pi*phase/(2*.40))**2,
                       np.cos(np.pi*(phase-.40)/(2*.60))**2)
        end=min(cursor+width,frames)
        motion[cursor:end]=amplitude*shape[:end-cursor]
        times.append(cursor/fps)
        cursor+=width+int(round(np.clip(rng.normal(mean_interval_s,1.15),2.,8.)*fps))
    return motion,times


def add_physical_blinks(controls,head,seed=407,amplitude=.25):
    """Add conservative eyelid micro-motion after the FLAME physical adaptor.

    Only the two eyelid channels change, with no clipping of unrelated joints.
    These actuator targets are fed to the unchanged stock MuJoCo dynamics.
    The stock lid mesh becomes visibly unnatural at larger commands and cannot
    currently represent a trustworthy full blink; .25 is an upper-bound
    diagnostic microclosure, not a true eye-closure solution.
    """
    values=np.asarray(controls,dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != head.model.nu or not np.isfinite(values).all():
        raise ValueError("Expected finite [frames,27] model-order actuator targets")
    envelope,times=blink_envelope(len(values),seed=seed,amplitude=amplitude)
    result=values.copy()
    for name in ("eyelid_l","eyelid_r"):
        idx=head.act_id[name]
        lo,hi=head.ctrl_range(name)
        result[:,idx]=np.clip(np.maximum(result[:,idx],envelope),lo,hi)
    return result,times
