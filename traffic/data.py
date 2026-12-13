"""Time-indexed, single-station windows for direct multi-horizon prediction."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HISTORY, HORIZONS, DAY = 12, 3, 288
STATIONS = np.linspace(0, 169, 16, dtype=int)
TRAIN_END, VAL_END, TEST_END = 37 * DAY, 49 * DAY, 62 * DAY
SEED = 2026


class TrafficData:
    def __init__(self, path, *, station_ids=STATIONS):
        with np.load(path, allow_pickle=False) as source:
            raw = source["data"]
        if raw.shape != (TEST_END, 170, 3):
            raise ValueError(f"Expected standard PeMS08 (17856, 170, 3), got {raw.shape}")
        self.flow = np.ascontiguousarray(raw[:, station_ids, 0], dtype=np.float32)
        if not np.isfinite(self.flow).all() or np.any(self.flow < 0):
            raise ValueError("Selected flow series contain invalid observations")
        self.mean = self.flow[:TRAIN_END].mean(axis=0, dtype=np.float64).astype(np.float32)
        self.std = self.flow[:TRAIN_END].std(axis=0, dtype=np.float64).astype(np.float32)
        self.std = np.maximum(self.std, 1e-6)
        self.norm = (self.flow - self.mean) / self.std
        step = np.arange(TEST_END)
        day_angle = 2 * np.pi * (step % DAY) / DAY
        # Python weekday index: July 1, 2016 was Friday (4).
        week_angle = 2 * np.pi * ((4 + step // DAY) % 7) / 7
        self.calendar = np.column_stack([np.sin(day_angle), np.cos(day_angle),
                                         np.sin(week_angle), np.cos(week_angle)]).astype(np.float32)

    @staticmethod
    def examples(lo, hi):
        """Inclusive origin is the last history step. Every target lies in [lo, hi)."""
        origins = np.arange(max(HISTORY - 1, lo - 1), hi - HORIZONS)
        return np.repeat(origins, len(STATIONS)), np.tile(np.arange(len(STATIONS)), len(origins))

    def inputs(self, origins, sensors, gaps=0, calendar=True):
        steps = origins[:, None] + np.arange(1 - HISTORY, 1)
        gaps = np.broadcast_to(gaps, origins.shape)
        if np.any(gaps < 0) or np.any(gaps >= HISTORY):
            raise ValueError("Each history must contain at least one observed point")
        cutoff = origins - gaps
        # Clamp the source index at the last observation, never read the held-out tail.
        normalized = self.norm[np.minimum(steps, cutoff[:, None]), sensors[:, None]]
        features = np.empty((*steps.shape, 6 if calendar else 2), dtype=np.float32)
        features[:, :, 0] = normalized
        features[:, :, 1] = steps <= cutoff[:, None]
        if calendar:
            features[:, :, 2:] = self.calendar[steps]
        return features

    def targets(self, origins, sensors):
        return self.flow[origins[:, None] + np.arange(1, HORIZONS + 1), sensors[:, None]]

    def restored(self, predictions, sensors):
        return np.maximum(0, predictions * self.std[sensors, None] + self.mean[sensors, None])

    def metadata(self):
        return {
            "start": "2016-07-01T00:00:00", "frequency_minutes": 5,
            "source_shape": [TEST_END, 170, 3], "flow_channel": 0,
            "stations": STATIONS.tolist(), "mean": self.mean.tolist(), "std": self.std.tolist(),
            "train_end": TRAIN_END, "val_end": VAL_END, "test_end": TEST_END,
            "history": HISTORY, "horizons": [1, 2, 3], "seed": SEED,
            "features": ["normalized_flow", "observed", "sin_day", "cos_day", "sin_week", "cos_week"],
            "period_hours": {"morning": [7, 9], "evening": [17, 19]},
            "start_convention": "Local calendar inferred from the published PeMS08 interval and 288 steps/day. NPZ has no timestamp field.",
        }
