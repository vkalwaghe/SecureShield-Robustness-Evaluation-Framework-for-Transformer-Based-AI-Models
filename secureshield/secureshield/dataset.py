import pandas as pd
from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from torch.utils.data import Dataset as _Dataset
else:
	_Dataset = object


class SimpleTextDataset(_Dataset):
	def __init__(self, csv_path, tokenizer_name, max_length=128):
		df = pd.read_csv(csv_path)
		# expect columns 'text' and 'label'
		self.texts = df['text'].astype(str).tolist()
		self.labels = df['label'].astype(int).tolist()
		# Delay importing transformers until runtime so the package can be inspected
		try:
			from transformers import AutoTokenizer
		except ModuleNotFoundError:
			raise ModuleNotFoundError("Missing dependency 'transformers'. Install it to use the dataset tokenizer.")
		self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
		self.max_length = max_length

	def __len__(self):
		return len(self.texts)

	def __getitem__(self, idx):
		text = self.texts[idx]
		label = self.labels[idx]
		enc = self.tokenizer(text, truncation=True, padding='max_length', max_length=self.max_length, return_tensors='pt')
		item = {k: v.squeeze(0) for k, v in enc.items()}
		item['labels'] = int(label)
		item['raw_text'] = text
		return item