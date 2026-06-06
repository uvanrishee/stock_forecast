import torch
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate_model(model, test_loader, device='cpu', close_scaler=None, close_col_idx=3):
    """
    Evaluate the model on a test DataLoader.

    Parameters
    ----------
    model        : trained TransformerModel
    test_loader  : DataLoader of (seq, target) pairs  — targets are in NORMALISED space
    device       : 'cpu' or 'cuda'
    close_scaler : if provided, used to denormalise predictions & actuals back to price space
    close_col_idx: column index of Close in the normalised feature matrix (default 3)

    Returns
    -------
    metrics      : dict with MAE, RMSE, R2, Direction_Accuracy (all in price space if scaler given)
    predictions  : np.ndarray  (price space)
    actuals      : np.ndarray  (price space)
    attention    : np.ndarray  (seq_len,) from last batch's first sequence
    """
    model.eval()
    predictions_norm = []
    actuals_norm     = []
    last_attn        = None

    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)

            # Try to extract real attention weights on the very last batch
            try:
                out, attn = model.forward_with_attention(batch_x[:1])
                outputs   = model(batch_x)
                last_attn = attn          # (seq_len,) numpy array
            except Exception:
                outputs = model(batch_x)

            predictions_norm.extend(outputs.squeeze().cpu().numpy().tolist())
            actuals_norm.extend(batch_y.numpy().tolist())

    predictions_norm = np.array(predictions_norm, dtype=np.float32)
    actuals_norm     = np.array(actuals_norm,     dtype=np.float32)

    # ── Denormalise to real price space if scaler supplied ────────────────
    if close_scaler is not None:
        def _denorm(arr):
            dummy = np.zeros((len(arr), close_scaler.n_features_in_), dtype=np.float32)
            dummy[:, close_col_idx] = arr
            return close_scaler.inverse_transform(dummy)[:, close_col_idx]

        predictions = _denorm(predictions_norm)
        actuals     = _denorm(actuals_norm)
    else:
        predictions = predictions_norm
        actuals     = actuals_norm

    # ── Metrics ───────────────────────────────────────────────────────────
    mae  = float(mean_absolute_error(actuals, predictions))
    rmse = float(np.sqrt(mean_squared_error(actuals, predictions)))
    r2   = float(r2_score(actuals, predictions))

    # Direction accuracy: how often did model predict the correct move direction?
    pred_dir   = np.sign(np.diff(predictions))
    actual_dir = np.sign(np.diff(actuals))
    dir_acc    = float(np.mean(pred_dir == actual_dir)) * 100  # percent

    metrics = {
        'MAE':               round(mae, 4),
        'RMSE':              round(rmse, 4),
        'R2':                round(r2, 4),
        'Direction_Accuracy': round(dir_acc, 2),
    }

    return metrics, predictions, actuals, last_attn
