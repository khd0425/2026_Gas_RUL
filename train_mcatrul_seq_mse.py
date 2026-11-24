import os
import torch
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
LR = 1e-4
EPOCHS = 20
MIN_SEQ = 1
MAX_SEQ = 99
SAMPLES_PER_EP = 50

def load_episode(ep):
    ep_path = os.path.join(BASE_DIR, ep)
    log = pd.read_csv(os.path.join(ep_path, "sensor_rul_log.csv"))
    temp = log[["temp_c","delta_t"]].values.astype(np.float32)
    import glob
    resize = (128,96)
    paut_files = sorted(glob.glob(os.path.join(ep_path,"paut","*.png")))
    ogi_files = sorted(glob.glob(os.path.join(ep_path,"ogi","*.png")))
    paut_imgs = []
    ogi_imgs = []
    for f in paut_files:
        img = Image.open(f).convert("L").resize(resize)
        arr = np.array(img, dtype=np.float32)/255.0
        paut_imgs.append(arr[...,None])
    for f in ogi_files:
        img = Image.open(f).convert("L").resize(resize)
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

class SyntheticDatasetSeq(torch.utils.data.Dataset):
    def __init__(self, eps):
        self.eps = eps
        self.cache = {}
    def __len__(self):
        return len(self.eps) * SAMPLES_PER_EP
    def __getitem__(self, idx):
        ep_idx = idx // SAMPLES_PER_EP
        ep = self.eps[ep_idx % len(self.eps)]
        if ep not in self.cache:
            self.cache[ep] = load_episode(ep)
        paut, ogi, temp, rul = self.cache[ep]
        max_t = min(MAX_SEQ, paut.shape[0]-1)
        t = np.random.randint(MIN_SEQ, max_t+1)
        paut_seq = torch.from_numpy(paut[:t+1])
        ogi_seq = torch.from_numpy(ogi[:t+1])
        temp_seq = torch.from_numpy(temp[:t+1])
        target = torch.tensor(rul[t], dtype=torch.float32)
        is_pre = torch.tensor(1.0 if rul[t] > 0 else 0.0, dtype=torch.float32)
        return paut_seq, ogi_seq, temp_seq, target, is_pre

def train():
    model = MCATRULModel(embed_dim=64, num_heads=4, num_layers=2).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    train_set = SyntheticDatasetSeq(TRAIN_EPS)
    val_set = SyntheticDatasetSeq(VAL_EPS)
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = torch.utils.data.DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    log_path = "/home/shtech/Projects/2026_GasDetection_Project/training_log_seq_mse.csv"
    with open(log_path,"w") as f:
        f.write("epoch,train_loss,val_mae,val_mape_nonzero\n")
    for epoch in range(1, EPOCHS+1):
        model.train()
        total_loss = 0.0
        n = 0
        eps = 1e-6
        for paut, ogi, temp, target, is_pre in tqdm(train_loader, desc=f"Epoch {epoch} train"):
            paut = paut.to(DEVICE)
            ogi = ogi.to(DEVICE)
            temp = temp.to(DEVICE)
            target = target.to(DEVICE)
            is_pre = is_pre.to(DEVICE)
            optimizer.zero_grad()
            pred, logvar, _ = model(paut, ogi, temp)
            pred = pred.squeeze()
            rel_err = torch.abs(pred - target) / (target + eps)
            mse_err = (pred - target) ** 2
            loss_pre = rel_err * is_pre
            loss_post = mse_err * (1.0 - is_pre)
            loss = 0.8 * loss_pre.mean() + 0.2 * loss_post.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            n += 1
        scheduler.step()
        avg_train = total_loss / n

        model.eval()
        mae_sum = 0.0
        mape_sum = 0.0
        nonzero_count = 0
        with torch.no_grad():
            for paut, ogi, temp, target, is_pre in val_loader:
                paut = paut.to(DEVICE)
                ogi = ogi.to(DEVICE)
                temp = temp.to(DEVICE)
                target = target.to(DEVICE)
                is_pre = is_pre.to(DEVICE)
                pred, logvar, _ = model(paut, ogi, temp)
                pred = pred.squeeze()
                mae_sum += torch.abs(pred - target).item()
                mask = (target > 0)
                if mask.any():
                    mape_sum += (torch.abs(pred - target)[mask] / (target[mask] + 1e-6)).sum().item()
                    nonzero_count += mask.sum().item()
        val_mae = mae_sum / len(val_loader)
        val_mape_nonzero = mape_sum / nonzero_count if nonzero_count > 0 else 0.0

        print(f"Epoch {epoch}: train_loss={avg_train:.4f}, val_mae={val_mae:.4f}, val_mape_nonzero={val_mape_nonzero:.4f}")
        with open(log_path,"a") as f:
            f.write(f"{epoch},{avg_train:.6f},{val_mae:.6f},{val_mape_nonzero:.6f}\n")
        torch.save(model.state_dict(), f"/home/shtech/Projects/2026_GasDetection_Project/mcatrul_seq_mse_epoch{epoch}.pt")
    print("Done")

if __name__ == "__main__":
    train()
