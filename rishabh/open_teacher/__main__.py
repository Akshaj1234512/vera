"""CLI: python -m open_teacher sine <partner.wav> [--agent wav | --stereo] --out teacher.npz"""

import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser(prog="open_teacher")
sub = parser.add_subparsers(dest="command", required=True)
sine = sub.add_parser("sine", help="write a degenerate sine-wave teacher (plumbing check only)")
sine.add_argument("input", type=Path, help="partner WAV (or stereo with --stereo) that defines the clock")
group = sine.add_mutually_exclusive_group()
group.add_argument("--agent", type=Path, help="aligned robot/agent speech WAV")
group.add_argument("--stereo", action="store_true", help="partner left, agent right")
sine.add_argument("--out", type=Path, required=True)
sine.add_argument("--freq", type=float, default=4.0, help="jaw oscillation frequency in Hz")

args = parser.parse_args()
if args.command == "sine":
    from .sine import write_teacher
    print(json.dumps(write_teacher(args.input, args.agent, args.stereo, args.out, args.freq), indent=2))
