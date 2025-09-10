import os, glob, random
import numpy as np
import cv2
from torch.utils.data import Dataset
from .features import image_to_graph

class FolderImageDataset(Dataset):
    '''
    Expects structure:
    root/
      classA/*.jpg|png
      classB/*.jpg|png
      ...
    '''
    def __init__(self, root, image_size=128, n_segments=200, compactness=10.0, lbp_radius=1, lbp_npoints=8, split='train', splits=(0.8,0.1,0.1), seed=42):
        self.root = root
        self.size = image_size
        self.n_segments = n_segments
        self.compactness = compactness
        self.lbp_radius = lbp_radius
        self.lbp_npoints = lbp_npoints

        classes = sorted([d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))])
        self.class_to_idx = {c:i for i,c in enumerate(classes)}
        samples = []
        for c in classes:
            for p in glob.glob(os.path.join(root, c, "*")):
                if p.lower().endswith((".jpg",".jpeg",".png",".bmp",".tif",".tiff")):
                    samples.append((p, self.class_to_idx[c]))

        random.Random(seed).shuffle(samples)
        n = len(samples)
        n_tr = int(splits[0]*n); n_va = int(splits[1]*n)
        if split == 'train':
            self.samples = samples[:n_tr]
        elif split == 'val':
            self.samples = samples[n_tr:n_tr+n_va]
        else:
            self.samples = samples[n_tr+n_va:]

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        path, y = self.samples[idx]
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
        X, edges, _ = image_to_graph(img,
                                     n_segments=self.n_segments,
                                     compactness=self.compactness,
                                     lbp_radius=self.lbp_radius,
                                     lbp_npoints=self.lbp_npoints)
        return {"x": X, "edge_index_np": edges, "y": y}

class ToyBlobsDataset(Dataset):
    '''Procedural two-class blobs for smoke tests.'''
    def __init__(self, num_samples=400, image_size=96, n_segments=120, compactness=10.0, lbp_radius=1, lbp_npoints=8, split='train', splits=(0.7,0.15,0.15), seed=42):
        rng = np.random.RandomState(seed)
        self.size = image_size
        self.n_segments = n_segments
        self.compactness = compactness
        self.lbp_radius = lbp_radius
        self.lbp_npoints = lbp_npoints

        xs = []
        for _ in range(num_samples):
            label = rng.randint(0,2)
            img = self._make_blob_image(self.size, label, rng)
            xs.append((img, label))
        rng.shuffle(xs)
        n = len(xs); n_tr = int(splits[0]*n); n_va = int(splits[1]*n)
        if split == 'train': self.data = xs[:n_tr]
        elif split == 'val': self.data = xs[n_tr:n_tr+n_va]
        else: self.data = xs[n_tr+n_va:]

    def _make_blob_image(self, s, label, rng):
        img = np.zeros((s,s,3), dtype=np.uint8) + 20
        # class 0: big red circle; class 1: big green circle
        color = (200,30,30) if label==0 else (30,200,30)
        center = (rng.randint(s//3, 2*s//3), rng.randint(s//3, 2*s//3))
        radius = rng.randint(s//6, s//4)
        img = cv2.circle(img, center, radius, color, -1)
        # add small noise dots
        for _ in range(50):
            y = rng.randint(0,s); x = rng.randint(0,s)
            img[y,x] = img[y,x] + rng.randint(-15,16, size=3)
        img = np.clip(img, 0, 255)
        return img

    def __len__(self): return len(self.data)

    def __getitem__(self, idx):
        img, y = self.data[idx]
        X, edges, _ = image_to_graph(img,
                                     n_segments=self.n_segments,
                                     compactness=self.compactness,
                                     lbp_radius=self.lbp_radius,
                                     lbp_npoints=self.lbp_npoints)
        return {"x": X, "edge_index_np": edges, "y": y}
