from dataclasses import dataclass


@dataclass
class Config:
	model_name: str = "distilbert-base-uncased"
	max_length: int = 128
	batch_size: int = 16
	# Default to CPU; detect device lazily via `get_device()` to avoid importing torch at module import time
	device: str = "cpu"
	seed: int = 42

	def get_device(self) -> str:
		try:
			import torch as _torch
			return "cuda" if _torch.cuda.is_available() else "cpu"
		except Exception:
			return "cpu"