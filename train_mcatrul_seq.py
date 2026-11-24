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
EPOCHS = 3
MIN_SEQ = 1
MAX_SEQ = 99

def load_episode(ep):
    ep_path = os.path.join(BASE_DIR, ep)
    log = pd.read_csv(os.path.join(ep_path, "sensor_rul_log.csv"))
    temp = log[["temp_c","delta_t"]].values.astype(np.float32)
    import glob
    from PIL import Image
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
    def __init__(self, eps, samples_per_ep=30):
        self.eps = eps
        self.samples_per_ep = samples_per_ep
        self.cache = {}
    def __len__(self):
        return len(self.eps) * self.samples_per_ep
    def __getitem__(self, idx):
        ep_idx = idx // self.samples_per_ep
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
        return paut_seq, ogi_seq, temp_seq, target

def aleatoric_loss(pred, logvar, target):
    loss = 0.5 * torch.exp(-logvar) * (pred - target)**2 + 0.5 * logvar
    return loss.mean()

def train():
    model = MCATRULModel(embed_dim=64, num_heads=4, num_layers=2).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    train_set = SyntheticDatasetSeq(TRAIN_EPS, samples_per_ep=300)
    val_set = SyntheticDatasetSeq(VAL_EPS, samples_per_ep=200)
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = torch.utils.data.DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    log_path = "/home/shtech/Projects/2026_GasDetection_Project/training_log_seq.csv"
    with open(log_path,"w") as f:
        f.write("epoch,train_loss,val_mae,val_nll\n")
    for epoch in range(1, EPOCHS+1):
        model.train()
        total_loss = 0.0
        n = 0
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
            n += 1
        avg_train_loss = total_loss / n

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
        torch.save(model.state_dict(), f"/home/shtech/Projects/2026_GasDetection_Project/mcatrul_seq_epoch{epoch}.pt")
    print("Training complete. Log:", log_path)

if __name__ == "__main__":
    train()
