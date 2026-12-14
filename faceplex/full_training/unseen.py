"""Prepare one new prerecorded dialogue, never used for any optimizer step."""

import argparse
import json

from .data import ROOT
from ..lip_sync.vocaset import private_dir
from ..semreact.prepare import KOKORO, audio_for, features_for, load_kokoro
from ..speech_features.extract import DEFAULT_MIMI, DEFAULT_MODEL, Extractor


PHRASES=(
    ("user","The bakery packed the blue box for the picnic."),
    ("agent","Perfect. Please bring my mug and the paper map."),
    ("user","Maybe we can meet by the bridge instead."),
    ("agent","No, the bridge path is muddy. How about the park bench?"),
    ("user","That works. I'll be there before noon."),
    ("agent","Brilliant. I'll bring the plum pie."),
)


def run(stage,device):
    out=private_dir(ROOT/"unseen-review-input")
    if stage=="audio":
        script=[dict(turn=i,speaker=speaker,text=text,proposed="idle",verified="idle",intensity=1)
                for i,(speaker,text) in enumerate(PHRASES)]
        (out/"dialogue.json").write_text(json.dumps(dict(id=out.name,split="review",sentences=script),indent=2)+"\n")
        if not (out/"audio.npz").exists():
            audio_for(out,load_kokoro(KOKORO))
    elif not (out/"features.safetensors").exists():
        features_for(out,Extractor(DEFAULT_MODEL,DEFAULT_MIMI,device))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("audio","features"))
    p.add_argument("--device",default="cuda:0")
    a=p.parse_args()
    run(a.stage,a.device)
