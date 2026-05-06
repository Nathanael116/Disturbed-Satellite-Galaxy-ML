import os
import ast
import joblib
from pathlib import Path
import random
import sys

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
from torch.utils.data import DataLoader
import dotenv

from src.model import GalaxyDataset
from src.training import preprocess, train
from src.model.network import GalaxyDisturbedMassNet
from src.training.seed import *

dotenv.load_dotenv()

# ================= CONFIG =================
DATA_DIR = os.getenv("DATA_DIR")
GALAXY_IDS = ast.literal_eval(os.getenv("GALAXY_IDS", "[]"))
TRAIN_RATIO = 0.8
SEED = 48

# ================= SETUP =================
set_seed(SEED)

ids = GALAXY_IDS.copy()
random.shuffle(ids)

split = int(len(ids) * TRAIN_RATIO)
train_ids, val_ids = ids[:split], ids[split:]

# ================= DATA =================
if DATA_DIR is None:
    raise RuntimeError
(
    train_X, train_y, train_baseline, train_mass,
    val_X, val_y, val_baseline, val_mass,
    scaler
) = preprocess(DATA_DIR, train_ids, val_ids)

joblib.dump(scaler, "outputs/scaler.pkl")

train_loader = DataLoader(GalaxyDataset(train_X, train_y), batch_size=64, shuffle=True)
val_loader = DataLoader(GalaxyDataset(val_X, val_y), batch_size=64)

# ================= MODEL =================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = GalaxyDisturbedMassNet().to(device)

# ================= TRAIN =================
train_losses, val_losses = train(
    model,
    train_loader,
    val_loader,
    device
)