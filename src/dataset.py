import torch
from torch.utils.data import Dataset
import pandas as pd

from transformers import AutoTokenizer

class AutoCaptionerDataset(Dataset):
    def __init__(self, meta_file, audio_directory, transform=None):
        self.metadata = pd.read_csv(meta_file)
        self.audio_directory = audio_directory
        self.transform = transform
        self.tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, index):
        audio_path = f"{self.audio_directory}/{self.metadata.iloc[index]['file_name']}"
        waveform, sample_rate = torch.load(audio_path)

        spectrogram = self.transform(waveform)
        caption = self.metadata.iloc[index]['caption']

        tokenized_caption = self.tokenizer(
            caption,
            padding='max_length',
            truncation=True,
            max_length=50,
            return_tensors="pt"
        )

        caption_ids = tokenized_caption['input_ids'].squeeze(0)
        return spectrogram, caption_ids
