"""FacePlex v2 motion blocks, flow-matching path and rolling Euler sampler."""

import torch
from torch import nn
from torch.nn import functional as F


DIM = 108
WIDTH = 512
FRAMES = 8
REF = 100
PAIRS = 4
HE = (100, 101, 102, 104, 105, 106, 107)
UNKNOWN = 4


class MotionAttention(nn.Module):
    """Evaluate the motion-query rows of self-attention over joined tokens."""

    def __init__(self):
        super().__init__()
        self.query = nn.Linear(WIDTH, WIDTH)
        self.key_value = nn.Linear(WIDTH, 2 * WIDTH)
        self.output = nn.Linear(WIDTH, WIDTH)

    def forward(self, motion, context):
        tokens = torch.cat((motion, context), dim=1)
        q = self.query(motion).unflatten(-1, (8, 64)).transpose(1, 2)
        k, v = self.key_value(tokens).unflatten(-1, (2, 8, 64)).unbind(dim=2)
        attended = F.scaled_dot_product_attention(q, k.transpose(1, 2), v.transpose(1, 2))
        return self.output(attended.transpose(1, 2).reshape_as(motion))


class MotionBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.first_norm = nn.LayerNorm(WIDTH)
        self.second_norm = nn.LayerNorm(WIDTH)
        self.first = MotionAttention()
        self.joint = MotionAttention()
        self.ffn = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 4*WIDTH),
                                 nn.GELU(), nn.Linear(4*WIDTH, WIDTH))

    def forward(self, x, motion_context, speech):
        x = x + self.first(self.first_norm(x), self.first_norm(motion_context))
        x = x + self.joint(self.second_norm(x), self.second_norm(speech))
        return x + self.ffn(x)


class MotionGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.motion = nn.Linear(DIM, WIDTH)
        self.speech = nn.Linear(4096, WIDTH)
        self.token_type = nn.Embedding(3, WIDTH)
        self.ref_type = nn.Embedding(2, WIDTH)
        self.behavior = nn.Embedding(5, WIDTH)
        self.state = nn.Embedding(2, WIDTH)
        self.phase = nn.Embedding(50, WIDTH)
        self.time = nn.ModuleList(nn.Sequential(nn.Linear(1, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH))
                                  for _ in range(2))
        self.motion_pos = nn.Parameter(torch.zeros(2, FRAMES, WIDTH))
        self.ref_pos = nn.Parameter(torch.zeros(REF, WIDTH))
        self.speech_pos = nn.Parameter(torch.zeros(PAIRS, WIDTH))
        self.layers = nn.ModuleList(MotionBlock() for _ in range(8))
        self.output = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, DIM))

    def frame_control(self, labels):
        return self.behavior(labels[..., 0]) + self.state(labels[..., 1]) + self.phase(labels[..., 2])

    def references(self, persona, style):
        base = self.token_type.weight[2] + self.ref_pos
        p = self.motion(persona) + base + self.ref_type.weight[0]
        s = self.motion(style) + base + self.ref_type.weight[1]
        return torch.cat((p, s), dim=1)

    def context(self, speech, history, old_labels, references, labels):
        previous = self.motion(history) + self.token_type.weight[1] + self.motion_pos[1]
        previous = previous + self.frame_control(old_labels)
        return (self.speech(speech) + self.speech_pos,
                torch.cat((previous, references), dim=1),
                self.frame_control(labels))

    def velocity(self, noisy, time, context):
        speech, motion_context, controls = context
        token = self.motion(noisy) + self.token_type.weight[0] + self.motion_pos[0] + controls
        token = token + sum(embed(time[..., i:i+1]) for i, embed in enumerate(self.time))
        for block in self.layers:
            token = block(token, motion_context, speech)
        return self.output(token)

    def forward(self, noisy, time, speech, history, old_labels, persona, style, labels):
        context = self.context(speech, history, old_labels, self.references(persona, style), labels)
        return self.velocity(noisy, time, context)


def component_values(group):
    """Broadcast group order (head/eye, expression/jaw) into native FLAME order."""
    head_eye, expression_jaw = group.split(1, dim=-1)
    return torch.cat((expression_jaw.expand(*group.shape[:-1], 100),
                      head_eye.expand(*group.shape[:-1], 3),
                      expression_jaw,
                      head_eye.expand(*group.shape[:-1], 4)),dim=-1)


def training_path(clean, generator=None):
    batch = len(clean)
    noise = torch.randn(clean.shape, device=clean.device, generator=generator)
    draws = torch.rand((batch, 2), device=clean.device, generator=generator)
    ticks = clean.new_zeros((batch, PAIRS, 2))
    ticks[..., 0] = clean.new_tensor([.75, .5, .25, 0]) + draws[:, :1]/4
    ticks[:, 0, 1] = draws[:, 1]
    time = ticks.repeat_interleave(2, dim=1)
    u = component_values(time)
    return torch.lerp(noise, clean, u), time, clean-noise


def euler_step(model, buffer, times, context, shared, scale=1.):
    rate = times.new_zeros(times.shape)
    rate[:2, 1] = .25
    if shared:
        rate[:, 0] = .125
    rate *= scale
    update = model.velocity(buffer, times.expand(len(buffer), -1, -1), context)
    return buffer + component_values(rate) * update.float(), times + rate


@torch.inference_mode()
def rollout(model, speech, controls, persona, styles, neutral, enabled, seed=1234, *, control_windows=None, substeps=1, reference_history=None):
    """Generate a track from supplied hidden windows, with a three-tick warm-up.

    Inputs are target-indexed and held at the boundaries. The caller controls
    which hidden states are available. This offline runner uses recorded caches.
    A router can provide per-tick control windows formed without future decisions.
    """
    n, device = len(speech), speech.device
    if not n or controls.shape != (2*n, 3) or styles.shape != (n, REF, DIM):
        raise ValueError("Expected two labeled motion frames per cached speech state")
    if control_windows is not None and control_windows.shape != (n, FRAMES, 3):
        raise ValueError("Expected one eight-frame conditioning plan per speech state")
    if substeps < 1 or (reference_history is not None and reference_history.shape != (2*n,DIM)):
        raise ValueError("Invalid Euler subdivision or reference-history dimensions")
    rng = torch.Generator(device=device).manual_seed(seed)

    def noise(count):
        return torch.randn((1, count, DIM), device=device, generator=rng)

    def warm_style(tick):
        return styles[max(0, tick)][None]

    history = neutral.expand(1, FRAMES, DIM).clone()
    old_labels = controls.new_zeros((1, FRAMES, 3))
    old_labels[..., 0] = UNKNOWN
    buffer = noise(FRAMES)
    times = speech.new_zeros((FRAMES, 2), dtype=torch.float32)
    frames = []
    for tick in range(-3, n):
        positions = (torch.arange(PAIRS, device=device) + tick).clamp(0, n-1)
        frame_indices = (torch.arange(FRAMES, device=device) + 2*tick).clamp(0, 2*n-1)
        references = model.references(persona[None], warm_style(tick))
        # Past held boundary states are for warm-up only. Negative positions are discarded.
        labels = (controls[frame_indices] if control_windows is None else control_windows[max(tick, 0)])[None]
        context = model.context(speech[positions][None], history, old_labels, references, labels)
        for i in range(4):
            for _ in range(substeps):
                buffer, times = euler_step(model, buffer, times, context, i < 2, 1/substeps)
        if tick >= 0:
            emitted = torch.where(enabled, buffer[:, :2], neutral)
            frames.append(emitted[0])
            committed = emitted if reference_history is None else reference_history[2*tick:2*tick+2][None]
            history = torch.cat((history[:, 2:], committed), dim=1)
            old_labels = torch.cat((old_labels[:, 2:], labels[:, :2]), dim=1)
        buffer = torch.cat((buffer[:, 2:], noise(2)), dim=1)
        times = torch.cat((times[2:], times.new_zeros((2, 2))), dim=0)
    return torch.cat(frames)
