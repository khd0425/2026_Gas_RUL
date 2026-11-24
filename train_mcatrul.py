import os
import torch
import torch.nn as nn
import pandas as pd
from PIL import Image
import numpy as np
from tqdm import tqdm
from hybrid_model_01 import MCATRULModel

BASE_DIR = "/home/shtech/Projects/2026_GasDetection_Project/synthetic_cryo_dataset_640x480"
EPISODES = [f"episode_{i:03d}" for i in range(10)]
TRAIN_EPS = EPISODES[:8]
VAL_EPS = EPISODES[8:]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 1
SEQ_LEN_MIN = 10
SEQ_STEP = 10
LR = 1e-4
EPOCHS = 10

def load_episode(ep):
    ep_path = os.path.join(BASE_DIR, ep)
    log = pd.read_csv(os.path.join(ep_path, "sensor_rul_log.csv"))
    temp = log[["temp_c","delta_t"]].values.astype(np.float32)
    # load images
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
    return paut_arr, ogi_two, temp, rul

class SyntheticDataset(torch.utils.data.Dataset):
    def __init__(self, eps, fixed_t=50):
        self.eps = eps
        self.fixed_t = fixed_t
    def __len__(self):
        return len(self.eps) * 1
    def __getitem__(self, idx):
        ep = self.eps[idx % len(self.eps)]
        paut, ogi, temp, rul = load_episode(ep)
        t = min(self.fixed_t, paut.shape[0]-1)
        paut_seq = torch.from_numpy(paut[:t+1])
        ogi_seq = torch.from_numpy(ogi[:t+1])
        temp_seq = torch.from_numpy(temp[:t+1])
        target = torch.tensor(rul[t], dtype=torch.float32)
        return paut_seq, ogi_seq, temp_seq, target

def aleatoric_loss(pred, logvar, target):
    loss = 0.5 * torch.exp(-logvar) * (pred - target)**2 + 0.5 * logvar
    return loss.mean()

def train():
    model = MCATRULModel(embed_dim=64, num_heads=4, num_layers=2).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    train_set = SyntheticDataset(TRAIN_EPS)
    val_set = SyntheticDataset(VAL_EPS)
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)

    log_path = "/home/shtech/Projects/2026_GasDetection_Project/training_log.csv"
    with open(log_path,"w") as f:
        f.write("epoch,train_loss,val_mae,val_nll\n")
    for epoch in range(1, EPOCHS+1):
        model.train()
        total_loss = 0.0
        for paut, ogi, temp, target in tqdm(train_loader, desc=f"Epoch {epoch} train"):
            paut = paut.to(DEVICE)
            ogi = ogi.to(DEVICE)
            temp = temp.to(DEVICE)
            target = target.to(DEVICE)
            optimizer.zero_grad()
            pred, logvar, _ = model(paut, ogi, temp)
            loss = aleatoric_loss(pred.squeeze(), logvar.squeeze(), target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_train_loss = total_loss / len(train_loader)

        model.eval()
        mae_sum = 0.0
        nll_sum = 0.0
        with torch.no_grad():
            for paut, ogi, temp, target in val_loader:
                paut = paut.to(DEVICE)
                ogi = ogi.to(DEVICE)
                temp = temp.to(DEVICE)
                target = target.to(DEVICE)
                pred, logvar, _ = model(paut, ogi, temp)
                mae_sum += torch.abs(pred.squeeze() - target).item()
                nll_sum += aleatoric_loss(pred.squeeze(), logvar.squeeze(), target).item()
        val_mae = mae_sum / len(val_loader)
        val_nll = nll_sum / len(val_loader)

        print(f"Epoch {epoch}: train_loss={avg_train_loss:.4f}, val_mae={val_mae:.4f}, val_nll={val_nll:.4f}")
        with open(log_path,"a") as f:
            f.write(f"{epoch},{avg_train_loss:.6f},{val_mae:.6f},{val_nll:.6f}\n")
        # save checkpoint
        torch.save(model.state_dict(), f"/home/shtech/Projects/2026_GasDetection_Project/mcatrul_epoch{epoch}.pt")
    print("Training complete. Log:", log_path)

if __name__ == "__main__":
    train()
