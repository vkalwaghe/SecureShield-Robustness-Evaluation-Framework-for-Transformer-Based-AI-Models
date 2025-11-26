"""Minimal CLI/demo for SecureShield.

This module provides a lightweight demo mode to verify the package loads and
that a model + tokenizer can be instantiated (if dependencies are installed).
"""
import argparse
from .config import Config
from .model_wrapper import ModelWrapper
from .dataset import SimpleTextDataset
from .utils import set_seed, simple_collate


def demo(config: Config):
    set_seed(config.seed)
    print('Loading model:', config.model_name)
    try:
        device = config.get_device() if hasattr(config, 'get_device') else config.device
        mw = ModelWrapper(config.model_name, device=device)
    except ModuleNotFoundError as e:
        print('Missing dependency:', e)
        print('To run the demo please install required packages (torch, transformers). Exiting demo.')
        return

    # try to load sample data if available
    try:
        ds = SimpleTextDataset('data/sample_data.csv', tokenizer_name=config.model_name, max_length=config.max_length)
        try:
            from torch.utils.data import DataLoader
            dl = DataLoader(ds, batch_size=config.batch_size, collate_fn=simple_collate)
        except ModuleNotFoundError:
            dl = None
    except Exception:
        ds = None
        dl = None

    if dl is None or len(dl) == 0:
        # fallback: quick sanity check using tokenizer
        preds, probs = mw.predict(["This is a test sentence."], max_length=config.max_length)
        print('Preds:', preds)
        print('Probs shape:', probs.shape)
        return

    # run one batch
    for batch in dl:
        preds, probs = mw.predict(batch['raw_text'])
        print('Batch preds sample:', preds[:5])
        break


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', default='demo', choices=['demo'], help='Mode to run')
    args = parser.parse_args()
    cfg = Config()
    if args.mode == 'demo':
        demo(cfg)


if __name__ == '__main__':
    main()
