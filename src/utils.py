import os, random
import numpy as np
import torch
from sklearn.metrics import f1_score

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, average='macro')

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
