"""Single-station networks with direct three-step residual predictions."""
import torch
from torch import nn
from torch.nn import functional as F

from .data import HISTORY


class FlowForecaster(nn.Module):
    def __init__(self, architecture, inputs, hidden):
        super().__init__()
        recurrent = {"gru": nn.GRU, "lstm": nn.LSTM}[architecture]
        self.rnn = recurrent(inputs, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 3)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        states, _ = self.rnn(x)
        return x[:, -1, :1] + self.head(states[:, -1])


class TemporalConvForecaster(nn.Module):
    def __init__(self, inputs, hidden):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Conv1d(inputs if i == 0 else hidden, hidden, kernel_size=3, dilation=dilation)
            for i, dilation in enumerate((1, 2, 4))
        )
        self.head = nn.Linear(hidden, 3)
        nn.init.zeros_(self.head.bias)

    def encode(self, x):
        states = x.transpose(1, 2)
        for layer in self.layers:
            padding = (layer.kernel_size[0] - 1) * layer.dilation[0]
            states = F.relu(layer(F.pad(states, (padding, 0))))
        return states[:, :, -1]

    def forward(self, x):
        return x[:, -1, :1] + self.head(self.encode(x))


class GraphTemporalForecaster(TemporalConvForecaster):
    def __init__(self, inputs, hidden):
        super().__init__(hidden, hidden)
        self.station = nn.Linear(inputs, hidden)
        self.neighbor = nn.Linear(2, hidden, bias=False)

    def forward(self, x):
        own, neighborhood = x[:, :, :-2], x[:, :, -2:]
        # Linear graph convolution over the target and its degree-normalized one-hop neighbors.
        states = F.relu(self.station(own) + self.neighbor(neighborhood))
        return own[:, -1, :1] + self.head(self.encode(states))


class TransformerForecaster(nn.Module):
    def __init__(self, inputs, hidden):
        super().__init__()
        self.input_projection = nn.Linear(inputs, hidden)
        self.position = nn.Parameter(torch.empty(1, HISTORY, hidden))
        nn.init.normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=4, dim_feedforward=2 * hidden, dropout=0, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.head = nn.Linear(hidden, 3)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        states = self.input_projection(x) + self.position[:, :x.size(1)]
        encoded = self.encoder(states)
        return x[:, -1, :1] + self.head(encoded[:, -1])


def build_forecaster(architecture, inputs, hidden):
    if architecture in ("gru", "lstm"):
        return FlowForecaster(architecture, inputs, hidden)
    return {
        "tcn": TemporalConvForecaster, "transformer": TransformerForecaster,
        "gcn_tcn": GraphTemporalForecaster,
    }[architecture](inputs, hidden)
