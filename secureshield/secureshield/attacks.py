from typing import Dict, Tuple, Optional


def _ensure_torch():
	try:
		import torch
		import torch.nn.functional as F
		return torch, F
	except ModuleNotFoundError as e:
		raise ModuleNotFoundError("'torch' is required to run attacks. Install torch to use attack functions") from e


def fgsm_embedding_attack(model_wrapper, batch: Dict, epsilon: float = 0.1, emb_name: str = 'embeddings') -> Tuple:
	"""Simple embedding-level FGSM attack.

	This function performs a single-step FGSM attack at the embedding level.
	It requires white-box access to the model so that gradients can be computed
	with respect to the embedding parameters.

	Args:
		model_wrapper: An object with attributes `model` (the nn.Module) and
			`device` (torch.device).
		batch: A dict containing input tensors (e.g. `input_ids`, `attention_mask`, `labels`).
		epsilon: Perturbation magnitude.
		emb_name: Substring to match the embedding module name.

	Returns:
		A tuple `(logits_adv, changed_mask)` where `logits_adv` are the logits after
		the perturbation and `changed_mask` is a boolean tensor indicating which
		samples had their predicted class changed.
	"""

	torch, F = _ensure_torch()

	model = model_wrapper.model
	device = getattr(model_wrapper, 'device', None)
	if device is None:
		# fall back to cpu
		device = torch.device('cpu')
	model.train()

	# Move inputs to device
	inputs = {k: v.to(device) for k, v in batch.items() if hasattr(v, 'to')}

	labels = inputs.get('labels', None)

	# Find embedding module
	embed_module = None
	for name, module in model.named_modules():
		if emb_name in name:
			embed_module = module
			break

	if embed_module is None:
		raise RuntimeError(f"Embedding module containing '{emb_name}' not found; adjust `emb_name`")

	# Try to locate the weight parameter on the embedding module
	emb_param = getattr(embed_module, 'weight', None)
	if emb_param is None:
		for p in embed_module.parameters():
			emb_param = p
			break

	if emb_param is None:
		raise RuntimeError('No parameter found on the embedding module')

	# Ensure gradients are enabled for the embedding parameter
	orig_requires_grad = emb_param.requires_grad
	emb_param.requires_grad_(True)

	# Forward + backward to get gradient on embeddings
	model.zero_grad()
	outputs = model(**inputs)
	if hasattr(outputs, 'loss') and outputs.loss is not None:
		loss = outputs.loss
	elif labels is not None and hasattr(outputs, 'logits'):
		loss = F.cross_entropy(outputs.logits.view(-1, outputs.logits.size(-1)), labels.view(-1))
	else:
		raise RuntimeError('Cannot determine loss for backward pass')

	loss.backward()

	if emb_param.grad is None:
		raise RuntimeError('No gradient for embedding parameter; check model/inputs')

	# Create perturbation and apply temporarily
	grad = emb_param.grad.data
	perturb = epsilon * torch.sign(grad)

	# Apply perturbation in-place to weights, run forward, then restore
	emb_param.data.add_(perturb)
	with torch.no_grad():
		outputs_adv = model(**inputs)

	# Restore original embedding parameters
	emb_param.data.sub_(perturb)
	emb_param.requires_grad_(orig_requires_grad)
	model.eval()

	logits_adv = outputs_adv.logits if hasattr(outputs_adv, 'logits') else outputs_adv
	logits_orig = outputs.logits if hasattr(outputs, 'logits') else outputs

	# Compute predicted classes and a mask of changed predictions
	preds_orig = logits_orig.argmax(dim=-1)
	preds_adv = logits_adv.argmax(dim=-1)
	changed_mask = (preds_orig != preds_adv).cpu()

	return logits_adv, changed_mask


def pgd_embedding_attack(model_wrapper, batch: Dict, epsilon: float = 0.1, alpha: float = 0.01, iters: int = 3, emb_name: str = 'embeddings') -> Tuple:
	"""Projected Gradient Descent attack at embedding level (iterative FGSM).

	Returns logits after attack and mask of changed predictions.
	"""
	torch, F = _ensure_torch()
	# We'll perform iterative small steps on embedding weights similar to FGSM
	model = model_wrapper.model
	device = getattr(model_wrapper, 'device', torch.device('cpu'))
	model.train()

	inputs = {k: v.to(device) for k, v in batch.items() if hasattr(v, 'to')}
	labels = inputs.get('labels', None)

	# locate embedding param
	embed_module = None
	for name, module in model.named_modules():
		if emb_name in name:
			embed_module = module
			break
	if embed_module is None:
		raise RuntimeError('Embedding module not found')

	emb_param = getattr(embed_module, 'weight', None)
	if emb_param is None:
		for p in embed_module.parameters():
			emb_param = p
			break
	if emb_param is None:
		raise RuntimeError('No embedding parameter')

	orig_requires_grad = emb_param.requires_grad
	emb_param.requires_grad_(True)

	# Save original data for projection
	orig_data = emb_param.data.clone()
	delta = torch.zeros_like(orig_data)

	for _ in range(iters):
		model.zero_grad()
		outputs = model(**inputs)
		if hasattr(outputs, 'loss') and outputs.loss is not None:
			loss = outputs.loss
		elif labels is not None and hasattr(outputs, 'logits'):
			loss = F.cross_entropy(outputs.logits.view(-1, outputs.logits.size(-1)), labels.view(-1))
		else:
			raise RuntimeError('Cannot determine loss')

		loss.backward()
		if emb_param.grad is None:
			break
		grad = emb_param.grad.data
		delta = delta + alpha * torch.sign(grad)
		# project back to epsilon-ball
		delta = torch.clamp(delta, -epsilon, epsilon)
		emb_param.data = orig_data + delta

	with torch.no_grad():
		outputs_adv = model(**inputs)

	# restore
	emb_param.data = orig_data
	emb_param.requires_grad_(orig_requires_grad)
	model.eval()

	logits_adv = outputs_adv.logits if hasattr(outputs_adv, 'logits') else outputs_adv
	logits_orig = outputs.logits if hasattr(outputs, 'logits') else outputs
	preds_orig = logits_orig.argmax(dim=-1)
	preds_adv = logits_adv.argmax(dim=-1)
	changed_mask = (preds_orig != preds_adv).cpu()
	return logits_adv, changed_mask


def textfooler_attack(model_wrapper, texts: list, max_changes: int = 3) -> list:
	"""Simplified TextFooler-like attack using WordNet synonyms.

	This function substitutes tokens with their synonyms (from NLTK WordNet)
	and returns a list of adversarial texts. This is a minimal implementation for demo.
	"""
	try:
		import nltk
		from nltk.corpus import wordnet
	except ModuleNotFoundError as e:
		raise ModuleNotFoundError("nltk and wordnet are required for textfooler_attack") from e

	nltk.download('wordnet', quiet=True)

	adv_texts = []
	for text in texts:
		words = text.split()
		changes = 0
		new_words = words.copy()
		for i, w in enumerate(words):
			if changes >= max_changes:
				break
			syns = wordnet.synsets(w)
			if not syns:
				continue
			# find first lemma that is different
			lemmas = syns[0].lemmas()
			candidate = None
			for lm in lemmas:
				name = lm.name().replace('_', ' ')
				if name.lower() != w.lower():
					candidate = name
					break
			if candidate:
				new_words[i] = candidate
				changes += 1

		adv_texts.append(' '.join(new_words))

	return adv_texts
