import os.path
import sys

import torch
from torch.nn import functional
import torchaudio
from torch.utils.data import DataLoader
from torch import optim, nn
from transformers import AutoTokenizer
from datasets import load_dataset, Audio, DatasetDict

from audio_encoder import AudioEncoder
from text_decoder import TextDecoder
from transformer import AudioCaptionTransformer


VOCAB_SIZE = 30522

def get_dataset() -> DatasetDict:
    dataset = load_dataset(
        "OpenSound/AudioCaps",
        "default", split='train'
    ).cast_column(
        "audio",
        Audio(sampling_rate=16000
    ))

    def sample_valid(batch):
        caption_valid = isinstance(batch["caption"], str) and len(batch["caption"]) > 0
        audio_valid = (
            batch["audio"] is not None and
            "array" in batch["audio"] and
            batch["audio"]["array"] is not None and
            batch["audio"]["array"].size > 0
        )
        return audio_valid and caption_valid

    return dataset.filter(sample_valid)

def preprocess_dataset(dataset, tokenizer, mel_transform, device):

    def preprocess_function(batch):
        audio_array = batch["audio"]["array"]
        audio_tensor = torch.tensor(audio_array).float()
        spectrogram = mel_transform(audio_tensor.to(device)).cpu()

        num_frames = spectrogram.shape[1]

        max_frames = 500
        if num_frames < max_frames:
            pad_width = max_frames - num_frames
            spectrogram = functional.pad(spectrogram, (0, pad_width), 'constant', 0)
        else:
            spectrogram = spectrogram[:, :max_frames]

        tokenized_caption = tokenizer(
            batch["caption"],
            padding='max_length',
            truncation=True,
            max_length=50,
            return_tensors="pt"
        )

        return {
            "spectrogram": spectrogram,
            "caption_ids": tokenized_caption['input_ids'].squeeze(0)
        }

    transformed_dataset = dataset.map(
        preprocess_function,
        remove_columns=dataset.column_names
    )
    transformed_dataset.set_format(
        type="torch",
        columns=["spectrogram", "caption_ids"]
    )
    return transformed_dataset



def train(model, dataloader, criterion, optimizer, device):
    epochs = 50
    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for batch in dataloader:
            spectrogram = batch["spectrogram"].unsqueeze(1).to(device)
            caption_ids = batch["caption_ids"].to(device)

            optimizer.zero_grad()
            output = model(spectrogram, caption_ids)

            targets = caption_ids[:, 1:].reshape(-1)
            output_for_loss = output.view(-1, VOCAB_SIZE)

            loss = criterion(output_for_loss, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.3f}")


def create_model(device, tokenizer):
    encoder = AudioEncoder(embed_dim=256, num_heads=4, num_layers=3)
    decoder = TextDecoder(vocab_size=VOCAB_SIZE, embed_dim=256, num_heads=4, num_layers=3)
    model = AudioCaptionTransformer(encoder, decoder).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)
    optimizer = optim.Adam(model.parameters(), lr=1e-5)
    return model, criterion, optimizer

def generate_caption(audio_path, device, mel_transform, model, tokenizer):
    waveform, sr = torchaudio.load(audio_path)
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)

    waveform = waveform.to(device)
    if sr != 16000:
        resampler = torchaudio.transforms.Resample(sr, 16000).to(device)
        waveform = resampler(waveform)

    spectrogram = mel_transform(waveform)
    frames_count = spectrogram.shape[2]
    if frames_count < 500:
        pad_width = 500 - frames_count
        spectrogram = functional.pad(spectrogram, (0, pad_width), 'constant', 0)
    else:
        spectrogram = spectrogram[:, :, :500]

    spectrogram = spectrogram.unsqueeze(0)
    model.eval()
    generated_ids = [tokenizer.cls_token_id]

    with torch.no_grad():
        memory = model.encoder(spectrogram)
        for _ in range(49):
            input_ids = torch.tensor([generated_ids], dtype=torch.long).to(device)
            decoder_output = model.decoder(target=input_ids, memory=memory)
            next_token_logits = decoder_output[:, -1, :]
            predicted_id = torch.argmax(next_token_logits, dim=-1).item()
            generated_ids.append(predicted_id)

            if predicted_id == tokenizer.sep_token_id:
                break

    caption = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return caption

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    model, criterion, optimizer = create_model(device, tokenizer)

    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000,
        n_mels=2**7,
        n_fft=2**10,
        hop_length=2**9
    ).to(device)

    model_path = "model.pth"
    if not os.path.isfile(model_path):
        dataset = get_dataset()
        transformed_dataset = preprocess_dataset(dataset, tokenizer, mel_transform, device)
        dataloader = DataLoader(transformed_dataset, batch_size=16, shuffle=True)
        train(model, dataloader, criterion, optimizer, device)
        torch.save(model.state_dict(), model_path)
    else:
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))

    model.eval()
    test_audio_path = sys.argv[1]
    print(generate_caption(test_audio_path, device, mel_transform, model, tokenizer))

if __name__ == "__main__":
    main()
