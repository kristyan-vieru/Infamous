import json
import random
import sys


class Strategy:
    def __init__(self, n_spots: int, n_casts: int):
        self.n_spots = n_spots
        self.n_casts = n_casts
        self.rng = random.Random(42)

        self.casts = [0] * n_spots
        self.big_hits = [0] * n_spots
        self.big_sum = [0.0] * n_spots
        self.base_sum = [0.0] * n_spots

        # Global prior estimates for big-school catch and base catch
        self.global_big_sum = 20.0
        self.global_big_count = 1
        self.threshold = 6.0

    def choose(self) -> int:
        # Try every spot once first
        for spot in range(self.n_spots):
            if self.casts[spot] == 0:
                return spot

        global_big_mean = self.global_big_sum / self.global_big_count
        best_spot = 0
        best_val = -1.0

        for spot in range(self.n_spots):
            n = self.casts[spot]
            hits = self.big_hits[spot]
            misses = n - hits

            # Optimistic Beta prior encourages testing each spot ~10 times for schools
            p_sample = self.rng.betavariate(1.0 + hits, 4.0 + misses)

            # Shrink spot's big-catch mean toward global big-catch mean
            spot_big_mean = (self.big_sum[spot] + global_big_mean) / (hits + 1.0)

            # Base catch mean (with mild optimism when misses == 0)
            base_mean = (self.base_sum[spot] + 1.5) / (misses + 1.0)

            # Add small exploration jitter for base means on early casts
            base_sample = base_mean + self.rng.gauss(0.0, 0.5 / (n ** 0.5))

            expected_catch = p_sample * spot_big_mean + (1.0 - p_sample) * max(0.0, base_sample)

            if expected_catch > best_val:
                best_val = expected_catch
                best_spot = spot

        return best_spot

    def update(self, spot: int, catch: float) -> None:
        self.casts[spot] += 1
        if catch >= self.threshold:
            self.big_hits[spot] += 1
            self.big_sum[spot] += catch
            self.global_big_sum += catch
            self.global_big_count += 1
        else:
            self.base_sum[spot] += catch


def main() -> None:
    with open("test-input.json") as f:
        rules = json.load(f)

    for _day in range(rules["n_days"]):
        agent = Strategy(rules["n_spots"], rules["n_casts"])
        for _cast in range(rules["n_casts"]):
            spot = agent.choose()
            print(spot, flush=True)
            catch = float(sys.stdin.readline())
            agent.update(spot, catch)


if __name__ == "__main__":
    main()