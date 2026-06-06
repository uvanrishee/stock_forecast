import os
import torch
import torch.nn as nn
from backend.ml.dataset import download_data, generate_sequences, StockDataset
from backend.ml.preprocess import compute_indicators, normalize_data
from backend.ml.models import TransformerModel
from backend.ml.train import train_model
from backend.ml.evaluate import evaluate_model
from torch.utils.data import DataLoader

SUPPORTED_STOCKS = ['AAPL', 'MSFT', 'NVDA', 'TSLA', 'GOOGL', 'META', 'AMZN', 'NFLX', 'AMD', 'INTC']

def retrain_weekly():
    print("Starting weekly retraining pipeline...")
    # Fetch Data
    raw_data = download_data(SUPPORTED_STOCKS, period="2y")
    
    all_sequences = []
    all_targets = []
    
    for ticker, df in raw_data.items():
        df_feat = compute_indicators(df)
        df_norm, _ = normalize_data(df_feat)
        seqs, targets = generate_sequences(df_norm, sequence_length=60)
        all_sequences.extend(seqs)
        all_targets.extend(targets)
        
    dataset = StockDataset(all_sequences, all_targets)
    
    # 80-20 split
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    feature_count = all_sequences[0].shape[1]
    
    print("Training Universal Transformer Model...")
    model = TransformerModel(feature_count=feature_count, d_model=64, num_heads=4, num_layers=4)
    model, val_loss = train_model(model, train_loader, val_loader, epochs=10)
    
    print("Evaluating Model...")
    metrics, _, _ = evaluate_model(model, val_loader)
    print("Metrics:", metrics)
    
    # Save the model
    model_path = os.path.join(os.path.dirname(__file__), 'backend', 'transformer_model.pth')
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}")

if __name__ == '__main__':
    retrain_weekly()
