#!/usr/bin/env python3
"""
Per-timestep RUL evaluation for MCAT RUL model.
Loads checkpoint trained with train_mcatrul_seq_mse.py and computes
MAE, MAPE, RMSE per episode and aggregated.
"""

import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from hybrid_model_01 import MCATRULModel

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_ROOT = "/home/shtech/Projects/2026_GasDetection_Project/synthetic_cryo_dataset_640x480"
CHECKPOINT = "/home/shtech/Projects/2026_GasDetection_Project/mcatrul_seq_mse_epoch17.pt"
EPISODES = [f"episode_{i:03d}" for i in range(1, 101)]

IMG_SIZE = (128, 96)

def load_episode_data(ep):
    ep_path = os.path.join(DATA_ROOT, ep)
    log = pd.read_csv(os.path.join(ep_path, "sensor_rul_log.csv"))
    temp = log[["temp_c","delta_t"]].values.astype(np.float32)
    import glob
    paut_files = sorted(glob.glob(os.path.join(ep_path,"paut","*.png")))
    ogi_files = sorted(glob.glob(os.path.join(ep_path,"ogi","*.png")))
    paut_imgs = []
    ogi_imgs = []
    for f in paut_files:
        img = Image.open(f).convert("L").resize(IMG_SIZE)
        arr = np.array(img, dtype=np.float32)/255.0
        paut_imgs.append(arr[...,None])
    for f in ogi_files:
        img = Image.open(f).convert("L").resize(IMG_SIZE)
        arr = np.array(img, dtype=np.float32)/255.0
        ogi_imgs.append(arr)
    paut_arr = np.stack(paut_imgs,0)
    paut_arr = np.moveaxis(paut_arr,-1,1)  # (T, C, H, W)
    ogi_arr = np.stack(ogi_imgs,0)
    diff = np.zeros_like(ogi_arr)
    diff[1:] = ogi_arr[1:]-ogi_arr[:-1]
    ogi_two = np.stack([ogi_arr,diff],1)  # (T, 2, H, W)
    rul = log["rul"].values.astype(np.float32)
    return paut_arr, ogi_two, temp, rul, log["step"].values

def load_model():
    model = MCATRULModel(embed_dim=64, num_heads=4, num_layers=2).to(DEVICE)
    ckpt = torch.load(CHECKPOINT, map_location=DEVICE)
    model.load_state_dict(ckpt)
    model.eval()
    return model

@torch.no_grad()
def evaluate_episode(model, ep):
    paut_arr, ogi_two, temp, rul, times = load_episode_data(ep)
    T = len(rul)
    preds = []
    trues = []
    for t in range(T):
        # sequence up to t inclusive
        paut_seq = torch.from_numpy(paut_arr[:t+1]).unsqueeze(0).to(DEVICE)  # (1,T,C,H,W)
        ogi_seq = torch.from_numpy(ogi_two[:t+1]).unsqueeze(0).to(DEVICE)   # (1,T,2,H,W)
        temp_seq = torch.from_numpy(temp[:t+1]).unsqueeze(0).to(DEVICE)     # (1,T,2)
        pred, logvar, _ = model(paut_seq, ogi_seq, temp_seq)
        preds.append(float(pred.item()))
        trues.append(float(rul[t]))
    return np.array(preds), np.array(trues), np.array(times)

def metrics_per_episode(preds, trues, eps, times):
    df = pd.DataFrame({"episode": eps, "time": times, "pred": preds, "true": trues})
    # Avoid division by zero for MAPE
    eps_metrics = []
    for ep, g in df.groupby("episode"):
        y = g["true"].values
        yhat = g["pred"].values
        mae = np.mean(np.abs(yhat - y))
        rmse = np.sqrt(np.mean((yhat - y) ** 2))
        # MAPE with epsilon
        mask = y != 0
        mape = np.mean(np.abs((yhat[mask] - y[mask]) / (y[mask] + 1e-8))) * 100 if np.any(mask) else np.nan
        eps_metrics.append({
            "episode": ep,
            "mae": mae,
            "rmse": rmse,
            "mape": mape,
            "n_samples": len(y)
        })
    eps_df = pd.DataFrame(eps_metrics)
    # Overall metrics
    overall_mae = np.mean(np.abs(preds - trues))
    overall_rmse = np.sqrt(np.mean((preds - trues) ** 2))
    mask = trues != 0
    overall_mape = np.mean(np.abs((preds[mask] - trues[mask]) / (trues[mask] + 1e-8))) * 100
    return eps_df, overall_mae, overall_rmse, overall_mape

def main():
    # Use a subset for quick evaluation (e.g., 10 episodes). Can scale to all.
    eval_eps = [f"episode_{i:03d}" for i in range(10)]  # first 10 for demo
    model = load_model()
    all_preds = []
    all_trues = []
    all_eps = []
    all_times = []
    for ep in eval_eps:
        preds, trues, times = evaluate_episode(model, ep)
        all_preds.append(preds)
        all_trues.append(trues)
        all_eps.extend([ep]*len(preds))
        all_times.extend(times.tolist())
    preds = np.concatenate(all_preds)
    trues = np.concatenate(all_trues)
    eps = np.array(all_eps)
    times = np.array(all_times)
    eps_df, overall_mae, overall_rmse, overall_mape = metrics_per_episode(preds, trues, eps, times)
    out_dir = "/home/shtech/Projects/2026_GasDetection_Project/eval_output"
    os.makedirs(out_dir, exist_ok=True)
    eps_df.to_csv(os.path.join(out_dir, "per_episode_metrics.csv"), index=False)
    # Summary
    summary = {
        "overall_mae": overall_mae,
        "overall_rmse": overall_rmse,
        "overall_mape": overall_mape,
        "n_episodes": eps_df.shape[0],
        "n_samples": len(preds)
    }
    pd.DataFrame([summary]).to_csv(os.path.join(out_dir, "summary_metrics.csv"), index=False)
    # Plot MAE per episode
    plt.figure(figsize=(10, 5))
    plt.plot(eps_df["episode"], eps_df["mae"], marker='o')
    plt.axhline(overall_mae, color='r', linestyle='--', label=f"Overall MAE {overall_mae:.4f}")
    plt.title("MAE per Episode")
    plt.xticks(rotation=90)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "mae_per_episode.png"))
    # Plot prediction vs true for first episode
    first_ep = eval_eps[0]
    mask = eps == first_ep
    plt.figure(figsize=(8, 6))
    plt.plot(times[mask], trues[mask], label="True RUL")
    plt.plot(times[mask], preds[mask], label="Pred RUL")
    plt.title(f"RUL Prediction vs True - {first_ep}")
    plt.xlabel("Time step")
    plt.ylabel("RUL")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "prediction_first_episode.png"))
    print("Evaluation complete")
    print(f"Overall MAE: {overall_mae:.4f}")
    print(f"Overall RMSE: {overall_rmse:.4f}")
    print(f"Overall MAPE: {overall_mape:.2f}%")
    print(f"Results saved to {out_dir}")

if __name__ == "__main__":
    main()
