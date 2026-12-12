"""Paper models. Every forward pass receives records from its own input windows."""
import torch
from torch import nn
import config as cfg
from Model.new_model import SpatioTemporalModel
from Spatial.new_graph_builder import GraphBuilder
from Baselines.GRU_ED import GRUEncoderDecoder
from Baselines.STGCN import STGCN

K = 0.6430325304733049
TAU = 0.034760647670440264
ABLATIONS = ('full', 'wo_tcn', 'wo_gat', 'wo_dynamic_graph', 'wo_cross_attention', 'autoregressive')
BASELINES = ('SVR', 'LSTM', 'GRU-ED', 'STGCN')


class StationLSTM(nn.Module):
    def __init__(self, direct=False):
        super().__init__()
        self.encoder = nn.LSTM(cfg.INPUT_DIM, cfg.EMBEDDING_DIM, batch_first=True)
        self.head = nn.Linear(cfg.EMBEDDING_DIM, cfg.PREDICTION_HORIZON) if direct else None

    def forward(self, x, records=None):
        batch, length, nodes, features = x.shape
        sequence = x.transpose(1, 2).reshape(batch * nodes, length, features)
        states, _ = self.encoder(sequence)
        if self.head is not None:
            return self.head(states[:, -1]).reshape(batch, nodes, -1)
        return states.reshape(batch, nodes, length, -1).transpose(1, 2).contiguous()


class LocalProjection(nn.Linear):
    def forward(self, records, features):
        return super().forward(features)


class Concatenation(nn.Linear):
    def forward(self, temporal, spatial):
        return super().forward(torch.cat((temporal, spatial), dim=-1))


class DistanceSTGCN(STGCN):
    def forward(self, x, records):
        distances = GraphBuilder.compute_distance_matrix(records[0][0]).to(x.device)
        weights = torch.exp(-K * distances)
        adjacency = weights / weights.sum(dim=1, keepdim=True)
        return super().forward(x, [{'adj': adjacency}])


class Rollout(nn.Module):
    """Feed the previous prediction back in input units, holding other inputs fixed."""
    def __init__(self, model, xs, ys):
        super().__init__()
        self.model = model
        self.factor = float(ys.scale_[0] / xs.scale_[0])
        self.offset = float((ys.mean_[0] - xs.mean_[0]) / xs.scale_[0])

    def forward(self, x, records):
        steps = []
        for _ in range(cfg.PREDICTION_HORIZON):
            pred = self.model(x, records)
            steps.append(pred)
            new = x[:, -1:].clone()
            new[:, 0, :, 0] = pred.detach().squeeze(-1) * self.factor + self.offset
            x = torch.cat((x[:, 1:], new), dim=1)
            records = [window[1:] + window[-1:] for window in records]
        return torch.cat(steps, dim=-1)


def build(variant, nodes, xs, ys, search=False):
    if variant == 'LSTM':
        return StationLSTM(direct=True)
    if variant == 'GRU-ED':
        return GRUEncoderDecoder(nodes)
    if variant == 'STGCN':
        return DistanceSTGCN(nodes)
    if variant not in ABLATIONS:
        raise ValueError(variant)
    model = SpatioTemporalModel(num_nodes=nodes, input_dim=cfg.INPUT_DIM,
        embedding_dim=cfg.EMBEDDING_DIM, sequence_length=cfg.SEQUENCE_LENGTH,
        prediction_horizon=1 if variant == 'autoregressive' else cfg.PREDICTION_HORIZON,
        decay_constant=K, similarity_threshold=TAU, num_heads=cfg.GAT_HEADS,
        use_hyper_heuristic=search)
    if variant == 'wo_tcn':
        model.temporal_encoder = StationLSTM()
    elif variant == 'wo_gat':
        model.spatial_encoder = LocalProjection(cfg.INPUT_DIM, cfg.EMBEDDING_DIM)
    elif variant == 'wo_dynamic_graph':
        model.spatial_encoder.graph_builder.distance_only = True
    elif variant == 'wo_cross_attention':
        model.fusion_layer = Concatenation(2 * cfg.EMBEDDING_DIM, cfg.EMBEDDING_DIM)
    elif variant == 'autoregressive':
        return Rollout(model, xs, ys)
    return model

