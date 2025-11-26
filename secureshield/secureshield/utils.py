import random
from typing import List




def set_seed(seed: int = 42):
    random.seed(seed)
    try:
        import numpy as _np
        _np.random.seed(seed)
    except Exception:
        pass

    try:
        import torch as _torch
        _torch.manual_seed(seed)
        if _torch.cuda.is_available():
            _torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def simple_collate(batch: List[dict]) -> dict:
    """Collate a list of dataset items into a batch dict suitable for model input.

    This collate assumes each item contains token tensors (input_ids, attention_mask, ...)
    and stacks them; `raw_text` is preserved as a list.
    """
    out = {}
    # stack tensor fields
    for k in batch[0].keys():
        if k == 'raw_text':
            out['raw_text'] = [b.get('raw_text') for b in batch]
            continue
        vals = [b[k] for b in batch]
        try:
            import torch as _torch
            out[k] = _torch.stack(vals, dim=0)
        except Exception:
            # if torch is not available, keep list
            out[k] = vals
    return out
