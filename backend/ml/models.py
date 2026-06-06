import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: (batch_size, seq_len, d_model)
        # pe shape: (max_len, 1, d_model) -> transpose to match (seq_len, batch_size, d_model)
        x = x.transpose(0, 1) # (seq_len, batch_size, d_model)
        x = x + self.pe[:x.size(0), :]
        return x.transpose(0, 1) # back to (batch_size, seq_len, d_model)

class TransformerModel(nn.Module):
    def __init__(self, feature_count, d_model=64, num_heads=4, num_layers=4, dropout=0.1):
        super(TransformerModel, self).__init__()
        self.d_model = d_model
        
        # Feature Projection
        self.feature_projection = nn.Linear(feature_count, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        
        # Transformer Encoder Layers
        encoder_layers = nn.TransformerEncoderLayer(d_model=d_model, nhead=num_heads, dropout=dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)
        
        # Global Pooling is done in forward pass
        
        # Output Head
        self.fc = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1)
        )

    def forward(self, x, return_attention=False):
        # x shape: (batch_size, seq_len, feature_count)
        
        # Feature Projection
        x = self.feature_projection(x) * math.sqrt(self.d_model)
        
        # Positional Encoding
        x = self.pos_encoder(x)
        
        # Attention - PyTorch TransformerEncoder doesn't natively return attention weights easily without hooks or custom implementation
        # For simplicity in this structure, we use standard, but in a real full product we'd inject a custom layer to extract attention.
        
        # Encoder
        x = self.transformer_encoder(x)
        
        # Global Average Pooling (over sequence length)
        # shape: (batch_size, seq_len, d_model) -> (batch_size, d_model)
        pooled = torch.mean(x, dim=1)
        
        # Output Head
        out = self.fc(pooled)
        return out

class LSTMModel(nn.Module):
    def __init__(self, feature_count, hidden_size=64, num_layers=2, dropout=0.1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(feature_count, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, 1)
        
    def forward(self, x):
        # x shape: (batch_size, seq_len, feature_count)
        out, _ = self.lstm(x)
        # Take the output of the last time step
        last_out = out[:, -1, :]
        return self.fc(last_out)
