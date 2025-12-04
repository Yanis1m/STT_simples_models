import torch
import torch.nn as nn
import math

class SimpleMLP(nn.Module):
    def __init__(self, n_mfcc, n_classes, hidden_size=512):
        super(SimpleMLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(n_mfcc, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, n_classes)
        )

    def forward(self, x):
        # x: (Batch, Time, n_mfcc)
        return self.net(x)

class CNNModel(nn.Module):
    def __init__(self, n_mels, n_classes):
        super(CNNModel, self).__init__()
        # Input: (Batch, 1, n_mels, Time)
        
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, stride=2), # (Batch, 32, n_mels/2, Time/2)
            
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, stride=2)  # (Batch, 32, n_mels/4, Time/4)
        )
        
        # Calculate feature size after flattening freq and channels
        # n_mels starts at 128 -> 64 -> 32
        # Channels: 32
        # Flattened dim: 32 * 32 = 1024
        self.feature_dim = 32 * (n_mels // 4)
        
        self.fc = nn.Sequential(
            nn.Linear(self.feature_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, n_classes)
        )

    def forward(self, x):
        # x: (Batch, Time, n_mels)
        # Transpose to (Batch, 1, n_mels, Time)
        x = x.unsqueeze(1).transpose(2, 3)
        
        x = self.conv(x) # (Batch, 32, n_mels/4, Time/4)
        
        # Transpose back to (Batch, Time/4, Features)
        x = x.permute(0, 3, 1, 2) # (Batch, Time/4, 32, n_mels/4)
        x = x.contiguous().view(x.size(0), x.size(1), -1) # (Batch, Time/4, 32 * n_mels/4)
        
        x = self.fc(x) # (Batch, Time/4, n_classes)
        return x

class RNNModel(nn.Module):
    def __init__(self, input_size, n_classes, hidden_size=512, num_layers=3, rnn_type='lstm', bidirectional=False):
        super(RNNModel, self).__init__()
        
        self.rnn_type = rnn_type.lower()
        self.bidirectional = bidirectional
        
        if self.rnn_type == 'lstm':
            self.rnn = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, bidirectional=bidirectional, dropout=0.1)
        elif self.rnn_type == 'gru':
            self.rnn = nn.GRU(input_size, hidden_size, num_layers, batch_first=True, bidirectional=bidirectional, dropout=0.1)
        else:
            raise ValueError("rnn_type must be 'lstm' or 'gru'")
            
        fc_input_size = hidden_size * 2 if bidirectional else hidden_size
        
        self.fc = nn.Sequential(
            nn.LayerNorm(fc_input_size),
            nn.Linear(fc_input_size, n_classes)
        )

    def forward(self, x):
        # x: (Batch, Time, Features)
        # RNN returns (output, (h_n, c_n))
        # output: (Batch, Time, hidden_size * num_directions)
        
        x, _ = self.rnn(x)
        
        x = self.fc(x)
        return x

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0) # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: (Batch, Time, d_model)
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

class TransformerModel(nn.Module):
    def __init__(self, input_size, n_classes, d_model=512, nhead=8, num_layers=4, dropout=0.1):
        super(TransformerModel, self).__init__()
        
        self.input_proj = nn.Linear(input_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, dropout)
        
        encoder_layers = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=2048, dropout=dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers)
        
        self.fc = nn.Linear(d_model, n_classes)
        self.d_model = d_model

    def forward(self, x):
        # x: (Batch, Time, Features)
        
        # Project to d_model
        x = self.input_proj(x) * math.sqrt(self.d_model)
        
        # Add positional encoding
        x = self.pos_encoder(x)
        
        # Transformer Encoder
        # We don't use a src_mask here because CTC handles variable lengths, 
        # but for strict correctness with padding we could use src_key_padding_mask.
        # For simplicity in this TP, we rely on the model learning to ignore padding or CTC handling it.
        x = self.transformer_encoder(x)
        
        # Output projection
        x = self.fc(x)
        return x
