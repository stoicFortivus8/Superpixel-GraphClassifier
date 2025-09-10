import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader as TorchDataLoader
from torch_geometric.loader import DataLoader as GeoDataLoader
from tqdm import tqdm
import numpy as np

from .dataset import FolderImageDataset, ToyBlobsDataset
from .model import GCNNet, GINNet, collate_graphs
from .utils import macro_f1, ensure_dir

def make_datasets(cfg):
    dcfg = cfg['data']
    if dcfg['name'] == 'toy':
        train_set = ToyBlobsDataset(num_samples=dcfg['num_samples'],
                                    image_size=dcfg['image_size'],
                                    n_segments=dcfg['superpixels'],
                                    compactness=dcfg['compactness'],
                                    lbp_radius=dcfg['lbp_radius'],
                                    lbp_npoints=dcfg['lbp_npoints'],
                                    split='train')
        val_set   = ToyBlobsDataset(num_samples=dcfg['num_samples'],
                                    image_size=dcfg['image_size'],
                                    n_segments=dcfg['superpixels'],
                                    compactness=dcfg['compactness'],
                                    lbp_radius=dcfg['lbp_radius'],
                                    lbp_npoints=dcfg['lbp_npoints'],
                                    split='val')
        test_set  = ToyBlobsDataset(num_samples=dcfg['num_samples'],
                                    image_size=dcfg['image_size'],
                                    n_segments=dcfg['superpixels'],
                                    compactness=dcfg['compactness'],
                                    lbp_radius=dcfg['lbp_radius'],
                                    lbp_npoints=dcfg['lbp_npoints'],
                                    split='test')
        num_classes = dcfg['num_classes']
    elif dcfg['name'] == 'folder':
        common = dict(image_size=dcfg['image_size'],
                      n_segments=dcfg['superpixels'],
                      compactness=dcfg['compactness'],
                      lbp_radius=dcfg['lbp_radius'],
                      lbp_npoints=dcfg['lbp_npoints'])
        train_set = FolderImageDataset(root=dcfg['root'], split='train', **common)
        val_set   = FolderImageDataset(root=dcfg['root'], split='val', **common)
        test_set  = FolderImageDataset(root=dcfg['root'], split='test', **common)
        num_classes = dcfg['num_classes']
    else:
        raise ValueError("Unknown data.name")
    return train_set, val_set, test_set, num_classes

def infer_input_dim(sample):
    # color_stats(6) + geom(4) + lbp(npoints+2)
    # from features.py; default lbp_npoints=8 -> 6+4+10=20
    x = sample["x"]
    return x.shape[1]

def make_model(cfg, in_dim, num_classes):
    mcfg = cfg['model']
    if mcfg['type'].lower() == 'gcn':
        return GCNNet(in_dim, mcfg['hidden_dim'], mcfg['layers'], num_classes, mcfg['dropout'])
    else:
        return GINNet(in_dim, mcfg['hidden_dim'], mcfg['layers'], num_classes, mcfg['dropout'])

def evaluate(model, loader, device):
    model.eval()
    ys, preds = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch.x, batch.edge_index, batch.batch)
            pred = out.argmax(dim=1).cpu().numpy()
            y = batch.y.view(-1).cpu().numpy()
            ys.append(y); preds.append(pred)
    ys = np.concatenate(ys); preds = np.concatenate(preds)
    return macro_f1(ys, preds)

def train(cfg):
    device = torch.device(cfg.get("device","cpu"))
    out_dir = cfg.get("output_dir","outputs/run")
    ensure_dir(out_dir)

    train_set, val_set, test_set, num_classes = make_datasets(cfg)
    # Peek for in_dim
    in_dim = infer_input_dim(train_set[0])

    model = make_model(cfg, in_dim, num_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.get("lr", 1e-3))
    criterion = nn.CrossEntropyLoss()

    # Build PyG loaders
    def pyg_collate(batch):
        from torch_geometric.data import Batch
        datas = []
        from .model import collate_graphs
        datas = collate_graphs(batch)
        return datas

    def list_to_batch(datas):
        from torch_geometric.data import Batch
        return Batch.from_data_list(datas)

    train_loader_core = TorchDataLoader(train_set, batch_size=cfg.get("batch_size",16), shuffle=True, collate_fn=pyg_collate)
    val_loader_core   = TorchDataLoader(val_set,   batch_size=cfg.get("batch_size",16), shuffle=False, collate_fn=pyg_collate)
    test_loader_core  = TorchDataLoader(test_set,  batch_size=cfg.get("batch_size",16), shuffle=False, collate_fn=pyg_collate)

    log_interval = cfg.get("log_interval", 20)
    best_val, best_state = -1.0, None

    for epoch in range(1, cfg.get("epochs",5)+1):
        model.train()
        pbar = tqdm(train_loader_core, desc=f"Epoch {epoch}")
        running = 0.0
        nsteps = 0
        for datas in pbar:
            batch = list_to_batch(datas).to(device)
            opt.zero_grad()
            out = model(batch.x, batch.edge_index, batch.batch)
            loss = criterion(out, batch.y.view(-1))
            loss.backward()
            opt.step()
            running += float(loss.item())
            nsteps += 1
            if nsteps % log_interval == 0:
                pbar.set_postfix(loss=running/nsteps)

        # evaluate
        val_loader = GeoDataLoader([d for b in val_loader_core for d in b], batch_size=cfg.get("batch_size",16), shuffle=False)
        val_f1 = evaluate(model, val_loader, device)
        if val_f1 > best_val:
            best_val = val_f1
            best_state = model.state_dict()

    if best_state is not None:
        model.load_state_dict(best_state)

    # test
    test_loader = GeoDataLoader([d for b in test_loader_core for d in b], batch_size=cfg.get("batch_size",16), shuffle=False)
    test_f1 = evaluate(model, test_loader, device)

    # save metrics
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump({"val_macro_f1": float(best_val), "test_macro_f1": float(test_f1)}, f, indent=2)
    # save model
    torch.save(model.state_dict(), os.path.join(out_dir, "model_best.pth"))
    print(f"Done. Best Val Macro-F1={best_val:.4f} | Test Macro-F1={test_f1:.4f}")
