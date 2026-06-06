import yfinance as yf
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

class StockDataset(Dataset):
    def __init__(self, sequences, targets):
        self.sequences = torch.tensor(sequences, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.targets[idx]

def download_data(tickers, period="5y"):
    data = {}
    for ticker in tickers:
        df = yf.download(ticker, period=period, progress=False)
        if not df.empty:
            # Flatten multiindex columns if they exist
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            data[ticker] = df[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
            # drop NaN rows
            data[ticker].dropna(inplace=True)
    return data

def generate_sequences(df, sequence_length=60):
    sequences = []
    targets = []
    
    data = df.values
    for i in range(len(data) - sequence_length):
        seq = data[i:(i + sequence_length)]
        target = data[i + sequence_length][3] # Close price is index 3
        sequences.append(seq)
        targets.append(target)
        
    return np.array(sequences), np.array(targets)
