from typing import Optional

import torch


def sample_token(
    logits: torch.Tensor,
    temperature: float = 0.0,
    top_p: float = 1.0,
    generator: Optional[torch.Generator] = None,
) -> int:
    """Pick the next token from 1-D logits; temperature 0 is greedy.

    Sampling runs on the CPU, so `generator` must be a CPU generator.
    """
    if temperature == 0:
        return int(logits.argmax())

    logits = logits.to("cpu", torch.float32)
    # Shifting the maximum to 0 leaves the softmax unchanged and, with the floor
    # on the divisor, keeps a tiny temperature from producing inf or nan.
    probs = torch.softmax((logits - logits.max()) / max(temperature, 1e-30), dim=-1)
    if top_p >= 1.0:
        return int(torch.multinomial(probs, 1, generator=generator))

    probs, token_ids = probs.sort(descending=True)
    # Keep a token if the mass before it is below top_p: always true for the first.
    mass_before = probs.cumsum(dim=-1) - probs
    probs = probs.where(mass_before < top_p, 0.0)
    return int(token_ids[torch.multinomial(probs, 1, generator=generator)])
