from collections import deque
import math
import numpy as np


class Detector:
    FEATURES = (
        "temperature_c",
        "humidity_pct",
        "vibration_g",
        "acoustic_db",
        "air_pressure_kpa",
        "co2_ppm",
    )

    PRIOR_STATS = {
        "temperature_c": (13.00, 0.22),
        "humidity_pct": (72.02, 0.58),
        "vibration_g": (0.120, 0.010),
        "acoustic_db": (32.10, 0.35),
        "air_pressure_kpa": (101.50, 0.05),
        "co2_ppm": (510.35, 10.50),
    }

    PERIODIC_FEATURES = {"temperature_c", "air_pressure_kpa"}

    def __init__(self):
        self.zone_state = {}

    def _get_state(self, zone: str) -> dict:
        if zone not in self.zone_state:
            self.zone_state[zone] = {
                "clean_long": {f: deque(maxlen=600) for f in self.FEATURES},
                "clean_local": {f: deque(maxlen=30) for f in self.FEATURES},
                "z_short": {f: deque(maxlen=6) for f in self.FEATURES},
                "ewma_z": {f: 0.0 for f in self.FEATURES},
            }
        return self.zone_state[zone]

    def _estimate_baseline(self, state: dict, feat: str) -> tuple[float, float]:
        prior_mean, prior_std = self.PRIOR_STATS[feat]
        long_buf = state["clean_long"][feat]
        local_buf = state["clean_local"][feat]

        if feat in self.PERIODIC_FEATURES:
            if len(local_buf) >= 10:
                arr = np.asarray(local_buf, dtype=float)
                mean = float(np.median(arr))
                mad = float(np.median(np.abs(arr - mean))) * 1.4826
                std = max(mad, prior_std * 0.85)
                return mean, std
            return prior_mean, prior_std

        if len(long_buf) >= 20:
            arr = np.asarray(long_buf, dtype=float)
            mean = float(np.median(arr))
            mad = float(np.median(np.abs(arr - mean))) * 1.4826
            std = max(mad, prior_std * 0.85)
            w = min(1.0, len(long_buf) / 100.0)
            mean = w * mean + (1.0 - w) * prior_mean
            std = w * std + (1.0 - w) * prior_std
            return mean, std

        return prior_mean, prior_std

    @staticmethod
    def _sigmoid(x: float) -> float:
        if x >= 0:
            z = math.exp(-min(x, 60.0))
            return 1.0 / (1.0 + z)
        z = math.exp(max(x, -60.0))
        return z / (1.0 + z)

    def update(self, reading: dict) -> float:
        zone = str(reading.get("bunker_zone", "default"))
        state = self._get_state(zone)

        z_now = {}
        for f in self.FEATURES:
            val = float(reading[f])
            if not math.isfinite(val):
                val = self.PRIOR_STATS[f][0]
            mean, std = self._estimate_baseline(state, f)
            z = (val - mean) / max(std, 1e-6)
            z_now[f] = z

        max_abs_z = max(abs(z) for z in z_now.values())
        point_evidence = (max_abs_z - 5.2) / 0.8

        z_clipped = {f: max(-4.5, min(4.5, z_now[f])) for f in self.FEATURES}

        l2_z = math.sqrt(sum(z * z for z in z_now.values()))
        win_means = {
            f: (sum(state["z_short"][f]) + z_clipped[f]) / (len(state["z_short"][f]) + 1)
            for f in self.FEATURES
        }
        l2_win = math.sqrt(sum(m * m for m in win_means.values()))
        collective_evidence = max(
            (l2_z - 6.2) / 0.7,
            min((l2_win - 3.6) / 0.45, (l2_z - 4.2) / 0.45),
        )

        alpha = 0.35
        max_ewma = 0.0
        max_win_single = 0.0
        for f in self.FEATURES:
            ewma = alpha * z_clipped[f] + (1.0 - alpha) * state["ewma_z"][f]
            if abs(z_now[f]) < 2.2 or (z_now[f] * ewma) < 0:
                ewma_eff = 0.0
            else:
                ewma_eff = abs(ewma)

            if abs(z_now[f]) < 2.2 or (z_now[f] * win_means[f]) < 0:
                win_eff = 0.0
            else:
                win_eff = abs(win_means[f])

            max_ewma = max(max_ewma, ewma_eff)
            max_win_single = max(max_win_single, win_eff)

        drift_evidence = max(
            (max_ewma - 2.45) / 0.35,
            (max_win_single - 2.65) / 0.35,
        )

        raw_evidence = max(point_evidence, collective_evidence, drift_evidence)
        score = float(min(1.0, max(0.0, self._sigmoid(raw_evidence))))

        for f in self.FEATURES:
            state["z_short"][f].append(z_clipped[f])
            state["ewma_z"][f] = alpha * z_clipped[f] + (1.0 - alpha) * state["ewma_z"][f]

        if score < 0.35 and max_abs_z < 3.8:
            for f in self.FEATURES:
                val = float(reading[f])
                if math.isfinite(val):
                    state["clean_long"][f].append(val)
                    state["clean_local"][f].append(val)

        return score