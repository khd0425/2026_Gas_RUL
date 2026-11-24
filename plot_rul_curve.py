import os
import torch
import pandas as pd
import numpy as np
from PIL import Image
from hybrid_model_01 import MCATRULModel

BASE_DIR = "/home/shtech/Projects/2026_GasDetection_Project/synthetic_cryo_dataset_640x480"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHECKPOINT = "/home/shtech/Projects/2026_GasDetection_Project/mcatrul_epoch10.pt"
EPISODE = "episode_008"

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
    rul = log["rul"].values.astype(np.float32)
    return paut_arr, ogi_two, temp, rul, log

model = MCATRULModel(embed_dim=64, num_heads=4, num_layers=2).to(DEVICE)
model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE))
model.eval()

paut_arr, ogi_two, temp, rul, log = load_episode(EPISODE)
preds = []
with torch.no_grad():
    for t in range(paut_arr.shape[0]):
        paut_seq = torch.from_numpy(paut_arr[:t+1]).unsqueeze(0).to(DEVICE)
        ogi_seq = torch.from_numpy(ogi_two[:t+1]).unsqueeze(0).to(DEVICE)
        temp_seq = torch.from_numpy(temp[:t+1]).unsqueeze(0).to(DEVICE)
        pred, logvar, _ = model(paut_seq, ogi_seq, temp_seq)
        preds.append(pred.item())
preds = np.array(preds)

import matplotlib.pyplot as plt
plt.figure(figsize=(8,5))
plt.plot(log['step'], log['rul'], label='True RUL', linewidth=2)
plt.plot(log['step'], preds, label='Pred RUL', linestyle='--')
plt.xlabel('Step')
plt.ylabel('RUL')
plt.title(f'RUL Prediction Curve - {EPISODE}')
plt.legend()
plt.grid(True)
out_path = '/home/shtech/Projects/2026_GasDetection_Project/rul_curve_ep008.png'
plt.savefig(out_path)
print('Saved', out_path)
