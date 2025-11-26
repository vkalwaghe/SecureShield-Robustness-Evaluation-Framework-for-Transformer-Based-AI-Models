from typing import Callable, Dict
import torch


def evaluate_attack(model_wrapper, data_loader, attack_fn: Callable):
    """Evaluate attack success rate and confidence drop.

    attack_fn is expected to accept `(model_wrapper, batch)` and return either an
    adversarial batch (dict) or a tuple `(logits_adv, changed_mask)`.
    """
    total = 0
    changed = 0
    conf_drop_sum = 0.0

    for batch in data_loader:
        total += 1
        # original output
        out = model_wrapper.forward_batch(batch)
        logits = out.logits if hasattr(out, 'logits') else out
        probs = torch.softmax(logits, dim=-1)
        top_conf_orig, _ = probs.max(dim=-1)

        # run attack
        try:
            adv_res = attack_fn(model_wrapper, batch)
        except Exception:
            adv_res = None

        if isinstance(adv_res, tuple) and len(adv_res) >= 1:
            logits_adv = adv_res[0]
            if not isinstance(logits_adv, torch.Tensor):
                # if attack returned wrapped outputs, try to extract logits
                logits_adv = getattr(logits_adv, 'logits', None)
        elif isinstance(adv_res, dict):
            out_adv = model_wrapper.forward_batch(adv_res)
            logits_adv = out_adv.logits if hasattr(out_adv, 'logits') else out_adv
        else:
            # attack did not produce adversarial example
            logits_adv = logits

        probs_adv = torch.softmax(logits_adv, dim=-1)
        top_conf_adv, _ = probs_adv.max(dim=-1)

        # compare predictions
        pred_orig = logits.argmax(dim=-1)
        pred_adv = logits_adv.argmax(dim=-1)
        changed += int((pred_orig != pred_adv).any())
        conf_drop_sum += float((top_conf_orig - top_conf_adv).abs().mean())

    attack_success_rate = changed / max(1, total)
    avg_conf_drop = conf_drop_sum / max(1, total)
    return {'attack_success_rate': attack_success_rate, 'avg_confidence_drop': avg_conf_drop}
