# TEP Fault Diagnosis: Autoencoder + LSTM
## Step 1: Environment Setup & Drive Mounting

import os, sys, time, warnings, gc
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from google.colab import drive

warnings.filterwarnings('ignore')
drive.mount('/content/drive')

# Configure Device
if torch.cuda.is_available():
    DEVICE = torch.device('cuda')
    torch.backends.cudnn.benchmark = True
    GPU_NAME = torch.cuda.get_device_name(0)
    # FIX: total_memory instead of total_mem
    GPU_VRAM_GB = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"✅ GPU: {GPU_NAME} ({GPU_VRAM_GB:.1f} GB)")
else:
    DEVICE = torch.device('cpu')
    GPU_VRAM_GB = 0
    print("⚠️ Running on CPU")

### Step 2: Adaptive Configuration

def get_adaptive_config(vram_gb):
    if vram_gb >= 30: return 1024, 32, 128, 3, 500
    elif vram_gb >= 14: return 512, 24, 96, 2, 300
    elif vram_gb >= 4: return 256, 16, 64, 2, 100
    else: return 64, 16, 64, 1, 50

class Config:
    DRIVE_PATH = 'Insert your drive path here to the foder'
    NUM_FEATURES = 52
    NUM_CLASSES = 21
    SEQ_LEN = 30
    EPOCHS_AE = 15
    EPOCHS_JOINT = 25
    LR_AE = 1e-3
    LR_JOINT = 5e-4
    BATCH_SIZE, LATENT_DIM, LSTM_HIDDEN, LSTM_LAYERS, SUBSAMPLE_RUNS = get_adaptive_config(GPU_VRAM_GB)

cfg = Config()
USE_AMP = DEVICE.type == 'cuda'
AMP_DEVICE = 'cuda' if USE_AMP else 'cpu'

### Step 3: Data Loading & Preprocessing

def create_sequences(df, feature_cols):
    X_list, y_list = [], []
    groups = df.groupby(['faultNumber', 'simulationRun'])
    for (fault, run), group in groups:
        data = group.sort_values('sample')[feature_cols].values
        for i in range(0, len(data) - cfg.SEQ_LEN + 1, cfg.SEQ_LEN // 2):
            seq = data[i:i + cfg.SEQ_LEN]
            X_list.append(seq)
            y_list.append(int(fault))
    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.int64)

feature_cols = [f'xmeas_{i}' for i in range(1, 42)] + [f'xmv_{i}' for i in range(1, 12)]

try:
    ff_train = pd.read_csv(f'{cfg.DRIVE_PATH}TEP_FaultFree_Training.csv')
    sel_runs = sorted(ff_train['simulationRun'].unique())[:cfg.SUBSAMPLE_RUNS]
    ff_train = ff_train[ff_train['simulationRun'].isin(sel_runs)]
    ff_train['faultNumber'] = 0

    f_train = pd.concat([chunk[chunk['simulationRun'].isin(sel_runs)] for chunk in pd.read_csv(f'{cfg.DRIVE_PATH}TEP_Faulty_Training.csv', chunksize=500000)])
    train_df = pd.concat([ff_train, f_train], ignore_index=True)

    scaler = StandardScaler()
    train_df[feature_cols] = scaler.fit_transform(train_df[feature_cols])
    X_train, y_train = create_sequences(train_df, feature_cols)

    print(f"✅ Data Processed: {X_train.shape[0]} training sequences created.")
    del train_df, ff_train, f_train; gc.collect()
except FileNotFoundError:
    print(f"❌ Error: Ensure datasets are in {cfg.DRIVE_PATH}")

### Step 4: Model Architecture

class Autoencoder(nn.Module):
    def __init__(self, in_features=52, latent_dim=16):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(in_features, 32), nn.ReLU(), nn.BatchNorm1d(32), nn.Linear(32, latent_dim), nn.ReLU())
        self.decoder = nn.Sequential(nn.Linear(latent_dim, 32), nn.ReLU(), nn.BatchNorm1d(32), nn.Linear(32, in_features))
    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z

class AE_LSTM_Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.autoencoder = Autoencoder(cfg.NUM_FEATURES, cfg.LATENT_DIM)
        self.lstm = nn.LSTM(cfg.LATENT_DIM, cfg.LSTM_HIDDEN, cfg.LSTM_LAYERS, batch_first=True, dropout=0.3, bidirectional=True)
        self.detect_head = nn.Linear(cfg.LSTM_HIDDEN * 2, 2)
        self.classify_head = nn.Linear(cfg.LSTM_HIDDEN * 2, cfg.NUM_CLASSES)

    def forward(self, x):
        B, T, F = x.shape
        recon, z = self.autoencoder(x.reshape(B*T, F))
        lstm_out, _ = self.lstm(z.reshape(B, T, -1))
        h = lstm_out[:, -1, :]
        return recon.reshape(B, T, F), self.detect_head(h), self.classify_head(h)

### Step 5: Training & Evaluation

class TEPDataset(Dataset):
    def __init__(self, X, y):
        self.X, self.y_class = torch.from_numpy(X), torch.from_numpy(y)
        self.y_detect = (self.y_class > 0).long()
    def __len__(self): return len(self.X)
    def __getitem__(self, idx): return self.X[idx], self.y_detect[idx], self.y_class[idx]

train_loader = DataLoader(TEPDataset(X_train, y_train), batch_size=cfg.BATCH_SIZE, shuffle=True)
model = AE_LSTM_Model(cfg).to(DEVICE)

# Phase 1: AE Pretraining
optimizer_ae = torch.optim.Adam(model.autoencoder.parameters(), lr=cfg.LR_AE)
criterion_mse = nn.MSELoss()
print("Training Autoencoder...")
for epoch in range(cfg.EPOCHS_AE):
    model.train()
    for X_b, _, _ in train_loader:
        X_b = X_b.to(DEVICE)
        optimizer_ae.zero_grad()
        recon, _ = model.autoencoder(X_b.view(-1, cfg.NUM_FEATURES))
        loss = criterion_mse(recon, X_b.view(-1, cfg.NUM_FEATURES))
        loss.backward()
        optimizer_ae.step()

print("Autoencoder Pretraining Complete.")

### Step 6: Joint Training (Detection + Classification)

def train_joint(model, train_loader, cfg):
    print(f"--- Starting Joint Training ({cfg.EPOCHS_JOINT} epochs) ---")
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.LR_JOINT)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.EPOCHS_JOINT)
    ce_loss = nn.CrossEntropyLoss()
    mse_loss = nn.MSELoss()
    scaler_amp = torch.amp.GradScaler("cuda", enabled=USE_AMP)

    for epoch in range(cfg.EPOCHS_JOINT):
        model.train()
        total_l_det, total_l_cls = 0, 0

        for X_batch, y_det, y_cls in train_loader:
            X_batch, y_det, y_cls = X_batch.to(DEVICE), y_det.to(DEVICE), y_cls.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=USE_AMP):
                recon, det_logits, cls_logits = model(X_batch)
                l_recon = mse_loss(recon, X_batch) * 0.1
                l_det = ce_loss(det_logits, y_det)
                l_cls = ce_loss(cls_logits, y_cls)
                loss = l_recon + l_det + l_cls

            scaler_amp.scale(loss).backward()
            scaler_amp.step(optimizer)
            scaler_amp.update()

            total_l_det += l_det.item()
            total_l_cls += l_cls.item()

        scheduler.step()
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1}/{cfg.EPOCHS_JOINT} | Det Loss: {total_l_det/len(train_loader):.4f} | Cls Loss: {total_l_cls/len(train_loader):.4f}")

train_joint(model, train_loader, cfg)

### Step 7: Final Evaluation

@torch.no_grad()
def final_evaluate(model, loader):
    model.eval()
    cls_preds, cls_true = [], []
    for X, _, yc in loader:
        X = X.to(DEVICE)
        _, _, cls = model(X)
        cls_preds.extend(cls.argmax(1).cpu().numpy())
        cls_true.extend(yc.numpy())

    print("\n--- FINAL CLASSIFICATION REPORT ---")
    print(classification_report(cls_true, cls_preds, target_names=['Normal'] + [f'Fault {i}' for i in range(1, 21)], zero_division=0))

final_evaluate(model, train_loader)
