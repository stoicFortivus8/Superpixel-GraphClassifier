import numpy as np
import cv2
from skimage import color
from skimage.segmentation import slic
from skimage.measure import regionprops
from skimage.feature import local_binary_pattern
import networkx as nx

def compute_superpixels(img, n_segments=200, compactness=10.0):
    # img: HxWxC, RGB [0,255]
    img_float = img.astype(np.float32) / 255.0
    segments = slic(img_float, n_segments=n_segments, compactness=compactness, start_label=0)
    return segments

def region_adjacency_graph(segments):
    # Build RAG via 4-neighborhood adjacency
    h, w = segments.shape
    g = nx.Graph()
    seg_ids = np.unique(segments)
    g.add_nodes_from(seg_ids.tolist())

    # neighbors via shifts
    for dy, dx in [(0,1),(1,0),(-1,0),(0,-1)]:
        ys = np.clip(np.arange(h) + dy, 0, h-1)
        xs = np.clip(np.arange(w) + dx, 0, w-1)
    # Edges along right and down only to avoid duplicates
    for y in range(h-1):
        for x in range(w-1):
            a = segments[y, x]
            b_right = segments[y, x+1]
            b_down  = segments[y+1, x]
            if a != b_right:
                g.add_edge(a, b_right)
            if a != b_down:
                g.add_edge(a, b_down)
    return g

def extract_region_features(img, segments, lbp_radius=1, lbp_npoints=8):
    # Convert to Lab for color stats; compute LBP on gray
    lab = color.rgb2lab(img)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    lbp = local_binary_pattern(gray, P=lbp_npoints, R=lbp_radius, method='uniform')

    props = regionprops(segments + 1)  # regionprops expects 1..K
    feats = {}
    for p in props:
        seg_id = p.label - 1
        mask = (segments == seg_id)
        # Color stats (L,a,b): mean, std
        L = lab[...,0][mask]; a = lab[...,1][mask]; b = lab[...,2][mask]
        color_stats = np.array([L.mean(), L.std(), a.mean(), a.std(), b.mean(), b.std()], dtype=np.float32)

        # Geometry: area, eccentricity, solidity, extent (safe defaults if missing)
        geom = np.array([
            float(p.area),
            float(getattr(p, 'eccentricity', 0.0) or 0.0),
            float(getattr(p, 'solidity', 0.0) or 0.0),
            float(getattr(p, 'extent', 0.0) or 0.0)
        ], dtype=np.float32)

        # LBP histogram (uniform patterns: npoints+2 bins)
        max_bins = lbp_npoints + 2
        hist, _ = np.histogram(lbp[mask], bins=max_bins, range=(0, max_bins), density=True)
        hist = hist.astype(np.float32)

        feats[seg_id] = np.concatenate([color_stats, geom, hist], axis=0)
    # Stack features in node-index order
    node_ids = sorted(feats.keys())
    X = np.stack([feats[i] for i in node_ids], axis=0) if node_ids else np.zeros((0, 6+4+lbp_npoints+2), dtype=np.float32)
    return X

def image_to_graph(img, n_segments=200, compactness=10.0, lbp_radius=1, lbp_npoints=8):
    segments = compute_superpixels(img, n_segments, compactness)
    g = region_adjacency_graph(segments)
    X = extract_region_features(img, segments, lbp_radius, lbp_npoints)
    # Map node ordering to [0..N-1]
    node_map = {node:i for i, node in enumerate(sorted(g.nodes))}
    edges = []
    for u, v in g.edges:
        edges.append((node_map[u], node_map[v]))
    return X, np.array(edges, dtype=np.int64), segments
