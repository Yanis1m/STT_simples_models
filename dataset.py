import os
import torch
import torchaudio
import torch.nn as nn
from torch.utils.data import Dataset
try:
    import librosa
    USE_LIBROSA = True
except ImportError:
    USE_LIBROSA = False

class TextTransform:
    """Maps characters to integers and vice versa."""
    def __init__(self):
        self.char_map = {}
        self.index_map = {}
        # Define a simple vocabulary: a-z, space, apostrophe
        # We can expand this based on the dataset, but for LJSpeech this covers most.
        # We'll scan the dataset to build the vocab dynamically or use a fixed one.
        # For simplicity and robustness, let's use a fixed common set for English.
        chars = "abcdefghijklmnopqrstuvwxyz '?!.,-"
        self.chars = list(chars)
        for i, char in enumerate(self.chars):
            self.char_map[char] = i + 1 # Reserve 0 for blank (CTC)
        self.index_map = {v: k for k, v in self.char_map.items()}

    def text_to_int(self, text):
        """ Converts text to an integer sequence """
        int_sequence = []
        for c in text.lower():
            if c in self.char_map:
                int_sequence.append(self.char_map[c])
        return int_sequence

    def int_to_text(self, labels):
        """ Converts an integer sequence to text """
        string = []
        for i in labels:
            if isinstance(i, torch.Tensor):
                i = i.item()
            if i in self.index_map:
                string.append(self.index_map[i])
        return ''.join(string)

class SpeechDataset(Dataset):
    def __init__(self, csv_file, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.text_transform = TextTransform()
        self.data = []
        
        # Read metadata
        with open(csv_file, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('|')
                if len(parts) >= 2:
                    file_id = parts[0]
                    text = parts[2] if len(parts) == 3 else parts[1] # Use normalized text if available
                    self.data.append((file_id, text))

        # Audio transforms
        # Audio transforms (only if using torchaudio for MFCC, but we can use librosa for everything or mix)
        # Let's stick to torchaudio for MFCC to keep it consistent with previous plan, 
        # but use librosa for loading if needed. 
        # Actually, if we use librosa.load, we get numpy array. Torchaudio transforms expect tensor.
        # So we convert to tensor.
        # Audio transforms
        # Use MelSpectrogram for Part 2
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=22050,
            n_fft=1024,
            hop_length=256,
            n_mels=128
        )
        # Keep MFCC for reference or fallback if needed, but we focus on MelSpectrogram
        # self.mfcc_transform = ...

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        file_id, text = self.data[idx]
        audio_path = os.path.join(self.root_dir, "wavs", file_id + ".wav")
        
        if USE_LIBROSA:
            waveform, sample_rate = librosa.load(audio_path, sr=22050) # Librosa resamples automatically
            waveform = torch.from_numpy(waveform).unsqueeze(0) # (1, time)
        else:
            waveform, sample_rate = torchaudio.load(audio_path)
            
            # Resample if necessary (LJSpeech is usually 22050Hz)
            if sample_rate != 22050:
                 resampler = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=22050)
                 waveform = resampler(waveform)

        # Extract MelSpectrogram
        # (Channel, n_mels, time) -> (n_mels, time) (assuming mono)
        # We keep the channel dimension for CNN if needed, but usually we treat it as (1, n_mels, time)
        # or just (n_mels, time) and add channel dim in model or collate.
        # Let's return (n_mels, time) and handle dimensions later.
        spec = self.mel_transform(waveform).squeeze(0)
        
        # Log Mel Spectrogram (Log-Mel)
        spec = torch.log(spec + 1e-9)
        
        # Normalize (Instance Norm)
        spec = (spec - spec.mean()) / (spec.std() + 1e-8)
        
        # No context splicing for CNN
        # spec: (n_mels, time)
        
        # Transpose to (time, n_mels) for consistency with previous pipeline?
        # CNNs usually expect (Batch, Channel, Freq, Time) or (Batch, Channel, Time, Freq).
        # PyTorch Conv2d expects (Batch, Channel, Height, Width).
        # Let's treat Time as Width and Freq as Height.
        # So we want (1, n_mels, time).
        # But `collate_fn` pads the time dimension.
        # If we return (n_mels, time), collate_fn needs to pad the last dimension.
        # Existing collate_fn pads dim 0 (time) if we transpose.
        # Let's transpose to (time, n_mels) here so collate_fn works as is (padding time),
        # and then transpose back in the model or training loop for CNN.
        spec = spec.transpose(0, 1) # (time, n_mels)

        # Convert text to integers
        label = torch.tensor(self.text_transform.text_to_int(text))

        return spec, label

def collate_fn(batch):
    # batch is a list of tuples (mfcc, label)
    mfccs = [item[0] for item in batch]
    labels = [item[1] for item in batch]
    
    # Pad MFCCs
    mfccs_padded = nn.utils.rnn.pad_sequence(mfccs, batch_first=True)
    # Pad Labels (with 0 or -1? usually -1 or 0 if 0 is blank. But CTC loss handles lengths)
    # Actually for CTC loss we need the lengths, and we can pad labels with anything (e.g. 0) 
    # as long as we provide target_lengths.
    # However, 0 is our blank token, so maybe pad with something else or just 0 if we are careful.
    # Let's pad with 0 (blank) but rely on lengths.
    labels_padded = nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=0)
    
    input_lengths = torch.tensor([mfcc.shape[0] for mfcc in mfccs])
    label_lengths = torch.tensor([len(label) for label in labels])
    
    return mfccs_padded, labels_padded, input_lengths, label_lengths
