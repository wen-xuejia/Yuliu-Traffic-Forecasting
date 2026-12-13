"""PeMS08 target windows augmented by verified, contemporaneous one-hop observations."""
import csv

import numpy as np

from .data import HISTORY, ROOT, STATIONS, TrafficData


GRAPH_PATH = ROOT / "data/pems08-distances.csv"
GRAPH_MODELS = {"gcn_tcn": True, "gcn_tcn_self": False}


class GraphTrafficData(TrafficData):
    def __init__(self, path, graph_path=GRAPH_PATH, *, use_neighbors=True):
        links = {int(station): set() for station in STATIONS}
        with graph_path.open(encoding="utf-8-sig", newline="") as stream:
            for edge in csv.DictReader(stream):
                first, second = int(edge["from"]), int(edge["to"])
                if not (0 <= first < 170 and 0 <= second < 170):
                    raise ValueError("PeMS08 graph index outside the sensor array")
                if first == second:
                    continue
                if first in links:
                    links[first].add(second)
                if second in links:
                    links[second].add(first)
        self.links = links
        self.use_neighbors = use_neighbors
        context = sorted(set(STATIONS).union(*links.values()))
        self.context_count = len(context) if use_neighbors else len(STATIONS)
        super().__init__(path, station_ids=context if use_neighbors else STATIONS)
        if use_neighbors:
            index = {station: i for i, station in enumerate(context)}
            self.neighbor_flow = np.zeros((len(self.flow), len(STATIONS)), dtype=np.float32)
            self.has_neighbors = np.array([bool(links[station]) for station in STATIONS])
            for i, station in enumerate(STATIONS):
                if links[station]:
                    neighbor_ids = [index[other] for other in sorted(links[station])]
                    self.neighbor_flow[:, i] = self.norm[:, neighbor_ids].mean(axis=1)
            targets = [index[station] for station in STATIONS]
            self.flow, self.norm = self.flow[:, targets], self.norm[:, targets]
            self.mean, self.std = self.mean[targets], self.std[targets]

    def inputs(self, origins, sensors, gaps=0, calendar=True):
        station = super().inputs(origins, sensors, gaps, calendar)
        neighbor = station[:, :, :2].copy()
        if self.use_neighbors:
            steps = origins[:, None] + np.arange(1 - HISTORY, 1)
            connected = self.has_neighbors[sensors]
            neighbor[connected, :, 0] = self.neighbor_flow[steps[connected], sensors[connected, None]]
            neighbor[connected, :, 1] = 1
        return np.concatenate((station, neighbor), axis=2)

    def metadata(self):
        return {**super().metadata(), "graph": {
            "contextStations": self.context_count,
            "useNeighbors": self.use_neighbors,
            "neighbors": {str(station): sorted(adjacent) for station, adjacent in self.links.items()},
            "mask": "Hide only the target station's latest readings. Neighbor history remains observable.",
        }}
