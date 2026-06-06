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
        # x: (batch_size, seq_len, d_model)
        x = x.transpose(0, 1)          # (seq_len, batch, d_model)
        x = x + self.pe[:x.size(0), :]
        return x.transpose(0, 1)       # (batch, seq_len, d_model)


class TransformerModel(nn.Module):
    def __init__(self, feature_count, d_model=64, num_heads=4, num_layers=4, dropout=0.1):
        super(TransformerModel, self).__init__()
        self.d_model     = d_model
        self.num_heads   = num_heads
        self.num_layers  = num_layers

        self.feature_projection = nn.Linear(feature_count, d_model)
        self.pos_encoder        = PositionalEncoding(d_model)

        encoder_layers = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, dropout=dropout, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)

        self.fc = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1)
        )

    # ── Standard forward (unchanged) ─────────────────────────────────────
    def forward(self, x):
        # x: (batch, seq_len, features)
        x = self.feature_projection(x) * math.sqrt(self.d_model)
        x = self.pos_encoder(x)
        x = self.transformer_encoder(x)
        pooled = torch.mean(x, dim=1)
        return self.fc(pooled)

    # ── Forward with real attention extraction ────────────────────────────
    def forward_with_attention(self, x):
        """
        Returns (output, attention_weights) where attention_weights is a
        (seq_len,) numpy array — the mean attention a query token receives
        across all heads and all encoder layers.
        """
        attn_maps = []   # one (seq_len, seq_len) per layer

        def make_hook(storage):
            """Register a forward hook on an encoder layer to grab attention."""
            def hook(module, inp, output):
                # TransformerEncoderLayer.self_attn is nn.MultiheadAttention
                # We re-run the attention in need_weights=True mode.
                src = inp[0]   # (batch, seq_len, d_model)  [batch_first=True]
                with torch.no_grad():
                    _, attn = module.self_attn(
                        src, src, src,
                        need_weights=True,
                        average_attn_weights=True   # avg over heads → (batch, tgt, src)
                    )
                # attn: (1, seq_len, seq_len) → mean over query tokens → (seq_len,)
                storage.append(attn[0].mean(dim=0).cpu())
            return hook

        handles = []
        for layer in self.transformer_encoder.layers:
            handles.append(layer.register_forward_hook(make_hook(attn_maps)))

        with torch.no_grad():
            x_proj = self.feature_projection(x) * math.sqrt(self.d_model)
            x_proj = self.pos_encoder(x_proj)
            enc    = self.transformer_encoder(x_proj)
            pooled = torch.mean(enc, dim=1)
            out    = self.fc(pooled)

        for h in handles:
            h.remove()

        # Stack layer maps and average → (seq_len,)
        if attn_maps:
            avg_attn = torch.stack(attn_maps).mean(dim=0).numpy()
        else:
            seq_len  = x.shape[1]
            avg_attn = (torch.ones(seq_len) / seq_len).numpy()

        return out, avg_attn


class LSTMModel(nn.Module):
    def __init__(self, feature_count, hidden_size=64, num_layers=2, dropout=0.1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(feature_count, hidden_size, num_layers,
                            batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])
