"""FacePlex's causal conversational pooling and confirmed behavior controls."""

from collections import deque

import torch
from torch import nn

from ..motion_generator.model import FRAMES, UNKNOWN


MEMORY = 25
LAMBDA_ROUTE = .5


def causal_pool(states):
    """Trailing current-inclusive mean with hidden-space zero padding at start."""
    prefix = torch.cat((torch.zeros_like(states[:1]), states.float().cumsum(dim=0)))
    end = torch.arange(1, len(prefix), device=states.device)
    return (prefix[end] - prefix[(end - MEMORY).clamp_min(0)]) / MEMORY


class BehaviorRouter(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 256), nn.GELU())
        self.reaction = nn.Linear(256, 4)
        self.state = nn.Linear(256, 2)

    def forward(self, pooled, speech_projection):
        x = self.trunk(speech_projection(pooled))
        return self.reaction(x), self.state(x)


class Confirmation:
    """Confirm reaction changes for two ticks. State is used immediately."""

    def __init__(self):
        self.reaction = 0
        self.candidate = 0
        self.repeat = 0
        self.phase = 0

    def step(self, proposed, speaking):
        if proposed == self.candidate:
            self.repeat += 1
        else:
            self.candidate = proposed
            self.repeat = 1
        if self.repeat >= 2 and proposed != self.reaction:
            self.reaction = proposed
            self.phase = 0
        result = (self.reaction, speaking, self.phase)
        self.phase = min(49, self.phase+2) if self.reaction else 0
        return result


def plans(ticks):
    """Keep today's accepted behavior and state throughout the current motion window."""
    future = ticks[:, None].expand(-1, FRAMES, -1).clone()
    active = (ticks[:, 0] != 0) & (ticks[:, 0] != UNKNOWN)
    phase = (ticks[:, 2:3] + torch.arange(FRAMES, device=ticks.device)).clamp_max(49)
    future[..., 2] = torch.where(active[:, None], phase, 0)
    return future


class RouterSession:
    """Consume one newly available 4096D hidden state per 80 ms tick."""

    def __init__(self, router, speech_projection):
        self.router = router
        self.speech_projection = speech_projection
        self.history = deque(maxlen=MEMORY)
        self.confirm = Confirmation()

    @torch.inference_mode()
    def step(self, hidden):
        if hidden.shape != (4096,):
            raise ValueError("Provide exactly one newly available PersonaPlex hidden state")
        self.history.append(hidden.float())
        pooled = torch.stack(tuple(self.history)).sum(0) / MEMORY
        reaction, state = self.router(pooled, self.speech_projection)
        reaction, state = reaction.float().softmax(-1), state.float().softmax(-1)
        proposed, speaking = torch.stack((reaction.argmax(), state.argmax())).tolist()
        return self.confirm.step(proposed, speaking), reaction, state


@torch.inference_mode()
def route(router, speech_projection, hidden):
    session = RouterSession(router, speech_projection)
    controls, reactions, states = zip(*(session.step(state) for state in hidden))
    ticks = torch.tensor(controls, dtype=torch.long, device=hidden.device)
    return ticks, torch.stack(reactions), torch.stack(states)
