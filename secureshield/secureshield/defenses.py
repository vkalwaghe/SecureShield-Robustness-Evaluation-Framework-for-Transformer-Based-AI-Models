import torch
from copy import deepcopy
import torch
from copy import deepcopy
import re
from typing import Callable, Dict


def input_sanitize(text: str) -> str:
    """Simple sanitizer: lowercase and remove non-alphanumeric characters."""
    t = text.lower()
    t = re.sub(r"[^a-z0-9\s]", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def adversarial_training_loop(model_wrapper, train_loader, attack_fn: Callable, optimizer, device: str = 'cpu'):
    """Simple loop that optionally augments each batch with an adversarial example and performs a training step.

    attack_fn can either return an adversarial batch (dict) or return None. If it returns a batch,
    that batch is used for the training step instead of the original.
    """
    model = model_wrapper.model
    model.train()
    for batch in train_loader:
        optimizer.zero_grad()

        # attempt to generate adversarial batch
        try:
            adv_batch = attack_fn(model_wrapper, batch)
        except Exception:
            adv_batch = None

        train_batch = adv_batch if isinstance(adv_batch, dict) else batch

        # prepare tensors
        batch_t = {k: v.to(device) for k, v in train_batch.items() if isinstance(v, torch.Tensor)}
        outputs = model(**batch_t)
        if hasattr(outputs, 'loss') and outputs.loss is not None:
            loss = outputs.loss
        elif 'labels' in batch_t and hasattr(outputs, 'logits'):
            loss = torch.nn.functional.cross_entropy(outputs.logits.view(-1, outputs.logits.size(-1)), batch_t['labels'].view(-1))
        else:
            # cannot compute loss -> skip
            continue

        loss.backward()
        optimizer.step()