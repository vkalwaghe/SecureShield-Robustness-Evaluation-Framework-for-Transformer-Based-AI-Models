from typing import List, Tuple, Dict, Any


class ModelWrapper:
	def __init__(self, model_name: str, num_labels: int = 2, device: str = 'cpu'):
		# Delay heavy imports until instantiation so importing this module
		# does not require torch/transformers to be installed.
		try:
			import torch as _torch
			from transformers import AutoModelForSequenceClassification, AutoTokenizer
		except ModuleNotFoundError as e:
			raise ModuleNotFoundError("Missing dependency: please install 'torch' and 'transformers' to use ModelWrapper") from e

		self.torch = _torch
		self.device = _torch.device(device)
		self.model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels).to(self.device)
		self.tokenizer = AutoTokenizer.from_pretrained(model_name)
		self.model.eval()

	def _move_batch_to_device(self, batch: Dict[str, Any]) -> Dict[str, Any]:
		return {k: v.to(self.device) for k, v in batch.items() if hasattr(v, 'to')}

	def predict(self, texts: List[str], max_length: int = 128) -> Tuple[List[int], Any]:
		enc = self.tokenizer(texts, truncation=True, padding=True, return_tensors='pt', max_length=max_length)
		enc = {k: v.to(self.device) for k, v in enc.items()}
		with self.torch.no_grad():
			out = self.model(**enc)
		logits = out.logits
		probs = self.torch.softmax(logits, dim=-1)
		preds = self.torch.argmax(probs, dim=-1).cpu().numpy().tolist()
		return preds, probs.cpu().numpy()

	def forward_batch(self, batch: Dict[str, Any]):
		# batch is a dict of tensors from dataset; ignore raw_text if present
		batch_t = self._move_batch_to_device({k: v for k, v in batch.items() if k != 'raw_text'})
		out = self.model(**batch_t)
		return out