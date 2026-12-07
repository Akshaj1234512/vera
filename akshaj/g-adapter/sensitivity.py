"""Does an observer notice when a face region is missing? cos(R(x), R(intended)) for edited faces."""
import random, sys, torch
import data as D, robots as RB
from observer import load_observer
dv = D.load("dev"); h, _ = D.windows(dv, 512, random.Random(5), D.T); want = torch.from_numpy(h).cuda()
h0 = torch.from_numpy(RB.rest_face()).cuda()
def drop(idx):
    x = want.clone(); x[..., idx] = h0[idx]; return x
groups = {"brows": RB.BROW, "lids": RB.LID, "head": [0, 1, 2], "gaze": [3, 4],
          "mouth": [RB.HUMAN_CHANNELS.index(c) for c in ("jaw_drop", "lower_lip_depressor", "upper_lip_raiser", "lip_corner_puller", "lip_corner_depressor", "lip_puckerer", "lip_stretcher", "chin_raiser")]}
for name in sys.argv[1:]:
    R = load_observer(name)
    with torch.no_grad():
        c = lambda x: (R(x) * R(want)).sum(-1).mean().item()
        print(f"{name:8s} " + "  ".join(f"no-{g} {c(drop(i)):.3f}" for g, i in groups.items()) + f"  different-moment {c(want[torch.randperm(len(want))]):.3f}")
