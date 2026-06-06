"""
retrain.py  –  Full training pipeline for the Stock Forecast Transformer.

Changes vs original:
  • Chronological 70/15/15 train/val/test split (no data leakage)
  • Per-epoch losses saved to  backend/loss_history.json
  • Post-training evaluation saved to  backend/eval_results.json
  • Attention weights from last test sequence saved inside eval_results.json
"""

import os
import json
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, Subset

from backend.ml.dataset    import download_data, generate_sequences, StockDataset
from backend.ml.preprocess import compute_indicators, normalize_data
from backend.ml.models     import TransformerModel
from backend.ml.train      import train_model
from backend.ml.evaluate   import evaluate_model

SUPPORTED_STOCKS = ['AAPL', 'MSFT', 'NVDA', 'TSLA', 'GOOGL', 'META', 'AMZN', 'NFLX', 'AMD', 'INTC']
BACKEND_DIR      = os.path.join(os.path.dirname(__file__), 'backend')
MODEL_PATH       = os.path.join(BACKEND_DIR, 'transformer_model.pth')
LOSS_HISTORY_PATH = os.path.join(BACKEND_DIR, 'loss_history.json')
EVAL_RESULTS_PATH = os.path.join(BACKEND_DIR, 'eval_results.json')

SEQUENCE_LENGTH = 60
EPOCHS          = 50
BATCH_SIZE      = 32
LEARNING_RATE   = 0.001


def chronological_split(dataset, train_frac=0.70, val_frac=0.15):
    """Return train / val / test Subsets using strict time ordering."""
    n          = len(dataset)
    train_end  = int(n * train_frac)
    val_end    = int(n * (train_frac + val_frac))
    return (
        Subset(dataset, range(0, train_end)),
        Subset(dataset, range(train_end, val_end)),
        Subset(dataset, range(val_end, n)),
    )


def retrain_weekly():
    print("=" * 60)
    print("  Stock Forecast – Full Retraining Pipeline")
    print("=" * 60)

    # ── 1. Download & preprocess ──────────────────────────────────────────
    print("\n[1/4] Downloading data …")
    raw_data = download_data(SUPPORTED_STOCKS, period="5y")

    all_sequences = []
    all_targets   = []
    # Keep a fitted scaler from the last ticker (used for denormalisation)
    last_scaler   = None

    for ticker, df in raw_data.items():
        df_feat = compute_indicators(df)
        df_norm, scaler = normalize_data(df_feat)
        seqs, targets   = generate_sequences(df_norm, sequence_length=SEQUENCE_LENGTH)
        all_sequences.extend(seqs)
        all_targets.extend(targets)
        last_scaler = scaler
        print(f"   {ticker}: {len(seqs)} sequences")

    all_sequences = np.array(all_sequences)
    all_targets   = np.array(all_targets)
    feature_count = all_sequences[0].shape[1]
    print(f"   Total sequences: {len(all_sequences)}, features: {feature_count}")

    # ── 2. Chronological split ────────────────────────────────────────────
    print("\n[2/4] Splitting data (70 / 15 / 15 chronological) …")
    dataset = StockDataset(all_sequences, all_targets)
    train_ds, val_ds, test_ds = chronological_split(dataset)
    print(f"   Train: {len(train_ds)}  Val: {len(val_ds)}  Test: {len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False)

    # ── 3. Train (capture per-epoch losses) ──────────────────────────────
    print(f"\n[3/4] Training Transformer ({EPOCHS} epochs) …")
    model = TransformerModel(feature_count=feature_count, d_model=64, num_heads=4, num_layers=4)
    model.to('cpu')

    criterion   = nn.MSELoss()
    optimizer   = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    train_losses, val_losses = [], []
    best_val, best_state = float('inf'), None

    for epoch in range(1, EPOCHS + 1):
        # ── train ──
        model.train()
        t_loss = 0.0
        for bx, by in train_loader:
            optimizer.zero_grad()
            out  = model(bx)
            loss = criterion(out.squeeze(), by)
            loss.backward()
            optimizer.step()
            t_loss += loss.item() * bx.size(0)
        t_loss /= len(train_loader.dataset)

        # ── val ──
        model.eval()
        v_loss = 0.0
        with torch.no_grad():
            for bx, by in val_loader:
                out    = model(bx)
                v_loss += criterion(out.squeeze(), by).item() * bx.size(0)
        v_loss /= len(val_loader.dataset)

        train_losses.append(round(t_loss, 6))
        val_losses.append(round(v_loss, 6))

        if v_loss < best_val:
            best_val   = v_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        print(f"   Epoch {epoch:3d}/{EPOCHS}  train={t_loss:.5f}  val={v_loss:.5f}")

    if best_state:
        model.load_state_dict(best_state)

    # Save loss history
    loss_history = {
        "epochs":       list(range(1, EPOCHS + 1)),
        "train_loss":   train_losses,
        "val_loss":     val_losses,
    }
    with open(LOSS_HISTORY_PATH, 'w') as f:
        json.dump(loss_history, f)
    print(f"\n   Loss history saved → {LOSS_HISTORY_PATH}")

    # ── 4. Evaluate on held-out test set ──────────────────────────────────
    print("\n[4/4] Evaluating on held-out test set …")
    metrics, preds, actuals, attn = evaluate_model(
        model, test_loader, close_scaler=last_scaler, close_col_idx=3
    )
    print("   Metrics:", metrics)

    # Prepare backtest series (use up to 500 points so JSON stays small)
    n_pts    = min(len(actuals), 500)
    step     = max(1, len(actuals) // n_pts)
    eval_results = {
        "metrics":       metrics,
        "backtest": {
            "actual":    actuals[::step].tolist(),
            "predicted": preds[::step].tolist(),
        },
        "attention": attn.tolist() if attn is not None else [],
    }
    with open(EVAL_RESULTS_PATH, 'w') as f:
        json.dump(eval_results, f)
    print(f"   Eval results saved → {EVAL_RESULTS_PATH}")

    # Save model weights
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"   Model saved → {MODEL_PATH}")
    print("\n  Retraining complete.")


if __name__ == '__main__':
    retrain_weekly()
