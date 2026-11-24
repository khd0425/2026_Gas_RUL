import os
import torch
import pandas as pd
from PIL import Image
import numpy as np
from hybrid_model_01 import MCATRULModel

def load_episode(episode_path):
    # Load sensor log
    csv_path = os.path.join(episode_path, "sensor_rul_log.csv")
    log = pd.read_csv(csv_path)
    temp_seq = log[["temp_c", "delta_t"]].values.astype(np.float32)  # (T,2)

    # Load PAUT images
    paut_dir = os.path.join(episode_path, "paut")
    paut_files = sorted([f for f in os.listdir(paut_dir) if f.endswith(".png")])
    paut_imgs = []
    for f in paut_files:
        img = Image.open(os.path.join(paut_dir, f)).convert("L")
        arr = np.array(img, dtype=np.float32) / 255.0
        paut_imgs.append(arr[..., None])
    paut_arr = np.stack(paut_imgs, axis=0)  # (T,H,W,1)
    paut_arr = np.moveaxis(paut_arr, -1, 1)  # (T,C,H,W)

    # Load OGI images
    ogi_dir = os.path.join(episode_path, "ogi")
    ogi_files = sorted([f for f in os.listdir(ogi_dir) if f.endswith(".png")])
    ogi_imgs = []
    for f in ogi_files:
        img = Image.open(os.path.join(ogi_dir, f)).convert("L")
        arr = np.array(img, dtype=np.float32) / 255.0
        ogi_imgs.append(arr)
    ogi_arr = np.stack(ogi_imgs, axis=0)  # (T,H,W)
    # Create diff channel
    diff = np.zeros_like(ogi_arr)
    diff[1:] = ogi_arr[1:] - ogi_arr[:-1]
    ogi_two_ch = np.stack([ogi_arr, diff], axis=1)  # (T,2,H,W)

    return paut_arr, ogi_two_ch, temp_seq, log["rul"].values

def main():
    base_dir = "/home/shtech/Projects/2026_GasDetection_Project/synthetic_cryo_dataset_640x480"
    episode_ids = [f"episode_{i:03d}" for i in range(10)]
    
    device = torch.device("cpu")
    model = MCATRULModel(embed_dim=64, num_heads=4, num_layers=2).to(device)
    model.eval()

    results = []
    for ep in episode_ids:
        ep_path = os.path.join(base_dir, ep)
        paut_arr, ogi_arr, temp_seq, true_rul = load_episode(ep_path)
        T = paut_arr.shape[0]
        # Use full sequence as one sample
        paut_tensor = torch.from_numpy(paut_arr).unsqueeze(0)  # (1,T,C,H,W)
        ogi_tensor = torch.from_numpy(ogi_arr).unsqueeze(0)
        temp_tensor = torch.from_numpy(temp_seq).unsqueeze(0)
        
        with torch.no_grad():
            pred_rul, log_var, modal_weights = model(paut_tensor, ogi_tensor, temp_tensor)
        pred_val = pred_rul.item()
        true_last = true_rul[-1]
        # Compute per-step? Model outputs only last step prediction. We'll also run sliding window?
        results.append({
            "episode": ep,
            "pred_rul_last": pred_val,
            "true_rul_last": int(true_last),
            "failure_step": int((true_rul == 0).argmax() if np.any(true_rul==0) else T)
        })
        print(f"{ep}: pred RUL (last step) = {pred_val:.3f}, true RUL (last step) = {true_last}")

    # Summary
    preds = [r["pred_rul_last"] for r in results]
    trues = [r["true_rul_last"] for r in results]
    mae = np.mean(np.abs(np.array(preds) - np.array(trues)))
    print("\n=== Summary ===")
    print(f"Episodes processed: {len(results)}")
    print(f"Mean Absolute Error (last step): {mae:.3f}")
    print("Note: Model weights are randomly initialized (untrained). This is a forward-pass demo.")

if __name__ == "__main__":
    main()
