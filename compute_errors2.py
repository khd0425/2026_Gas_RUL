import os
import torch
import pandas as pd
import numpy as np
from PIL import Image
from hybrid_model_01 import MCATRULModel

BASE_DIR = "/home/shtech/Projects/2026_GasDetection_Project/synthetic_cryo_dataset_640x480"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHECKPOINT = "/home/shtech/Projects/2026_GasDetection_Project/mcatrul_epoch10.pt"

def load_episode(ep):
    ep_path = os.path.join(BASE_DIR, ep)
    log = pd.read_csv(os.path.join(ep_path, "sensor_rul_log.csv"))
    temp = log[["temp_c","delta_t"]].values.astype(np.float32)
    import glob
    paut_files = sorted(glob.glob(os.path.join(ep_path,"paut","*.png")))
    ogi_files = sorted(glob.glob(os.path.join(ep_path,"ogi","*.png")))
    paut_imgs = []
    ogi_imgs = []
    for f in paut_files:
        img = Image.open(f).convert("L")
        arr = np.array(img, dtype=np.float32)/255.0
        paut_imgs.append(arr[...,None])
    for f in ogi_files:
        img = Image.open(f).convert("L")
        arr = np.array(img, dtype=np.float32)/255.0
        ogi_imgs.append(arr)
    paut_arr = np.stack(paut_imgs,0)
    paut_arr = np.moveaxis(paut_arr,-1,1)
    ogi_arr = np.stack(ogi_imgs,0)
    diff = np.zeros_like(ogi_arr)
    diff[1:] = ogi_arr[1:]-ogi_arr[:-1]
    ogi_two = np.stack([ogi_arr,diff],1)
    return paut_arr, ogi_two, temp, log

model = MCATRULModel(embed_dim=64, num_heads=4, num_layers=2).to(DEVICE)
model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE))
model.eval()

episodes = [f"episode_{i:03d}" for i in range(10)]
results = []
for ep in episodes:
    paut_arr, ogi_two, temp, log = load_episode(ep)
    preds = []
    with torch.no_grad():
        for t in range(paut_arr.shape[0]):
            paut_seq = torch.from_numpy(paut_arr[:t+1]).unsqueeze(0).to(DEVICE)
            ogi_seq = torch.from_numpy(ogi_two[:t+1]).unsqueeze(0).to(DEVICE)
            temp_seq = torch.from_numpy(temp[:t+1]).unsqueeze(0).to(DEVICE)
            pred, _, _ = model(paut_seq, ogi_seq, temp_seq)
            preds.append(pred.item())
    preds = np.array(preds)
    true = log["rul"].values
    mae = np.mean(np.abs(preds - true))
    mask = true > 0
    if mask.sum()>0:
        mape = np.mean(np.abs((preds[mask] - true[mask])/true[mask]))*100
    else:
        mape = np.nan
    rmse = np.sqrt(np.mean((preds - true)**2))
    results.append({"episode":ep,"MAE":mae,"MAPE_nonzero":mape,"RMSE":rmse})

df = pd.DataFrame(results)
print(df)
print("\nAverage MAE:", df["MAE"].mean())
print("Average MAPE_nonzero:", df["MAPE_nonzero"].mean())
print("Average RMSE:", df["RMSE"].mean())
df.to_csv("/home/shtech/Projects/2026_GasDetection_Project/rul_errors.csv", index=False)
