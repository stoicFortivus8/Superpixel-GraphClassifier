import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, GINConv, global_mean_pool

class GCNNet(nn.Module):
    def __init__(self, in_dim, hidden_dim=64, layers=3, num_classes=2, dropout=0.2):
        super().__init__()
        assert layers >= 2
        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(in_dim, hidden_dim))
        for _ in range(layers-2):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
        self.convs.append(GCNConv(hidden_dim, hidden_dim))
        self.lin = nn.Linear(hidden_dim, num_classes)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.ReLU()

    def forward(self, x, edge_index, batch):
        for conv in self.convs:
            x = self.act(conv(x, edge_index))
            x = self.dropout(x)
        x = global_mean_pool(x, batch)
        return self.lin(x)

class GINNet(nn.Module):
    def __init__(self, in_dim, hidden_dim=64, layers=3, num_classes=2, dropout=0.2):
        super().__init__()
        assert layers >= 2
        self.convs = nn.ModuleList()
        mlp = lambda a,b: nn.Sequential(nn.Linear(a,b), nn.ReLU(), nn.Linear(b,b))
        self.convs.append(GINConv(mlp(in_dim, hidden_dim)))
        for _ in range(layers-1):
            self.convs.append(GINConv(mlp(hidden_dim, hidden_dim)))
        self.lin = nn.Linear(hidden_dim, num_classes)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.ReLU()

    def forward(self, x, edge_index, batch):
        for conv in self.convs:
            x = self.act(conv(x, edge_index))
            x = self.dropout(x)
        x = global_mean_pool(x, batch)
        return self.lin(x)

def collate_graphs(batch):
    # Convert numpy node features/edges to PyG Data objects and batch them
    datas = []
    for item in batch:
        x = torch.tensor(item["x"], dtype=torch.float32)
        edge_index_np = item["edge_index_np"]
        if edge_index_np.size == 0:
            # no edges -> single isolated graph
            edge_index = torch.zeros((2,0), dtype=torch.long)
        else:
            e = torch.from_numpy(edge_index_np.T.astype('int64'))
            # add symmetric edges for undirected
            edge_index = torch.cat([e, e[[1,0],:]], dim=1)
        y = torch.tensor([item["y"]], dtype=torch.long)
        datas.append(Data(x=x, edge_index=edge_index, y=y))
    return datas
