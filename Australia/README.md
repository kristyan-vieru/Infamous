# The Drunken Mario Adventures

**Flag: `SIGMOID_TANH`**

## 1. What the binary is

`marathon-lab` is a Python 3.12 + pygame + numpy application, compiled with **Nuitka** in *onefile* mode.

### Executable structure

- The executable contains a payload that starts with the marker `KAY`, followed by a **zstd** frame (`28 B5 2F FD`).
- Once decompressed, the payload is a list of files, each stored as: name (UTF‑16, `\0`-terminated) + size (8 bytes, little-endian) + content.
- The important files:
  - `main.dll` (Windows) / the main binary (Linux): the application code, compiled to C;
  - `lab/proven.npy`: 1,902 `float32` weights of a neural network;
  - the pygame, SDL2 and numpy libraries and the Python runtime.

### Application modules

Nuitka keeps each module's constants (names, strings, numbers) in plain form. The application has five modules:

| Module | Role |
| --- | --- |
| `lab.level` | level map: `TILES`, `PIPE`, `BRICK`, `QUESTION`, `POLE`, `COIN_SITES`, `COIN_ROW`, `ENEMY_SPAWNS` |
| `lab.engine` | physics and environment (`MarathonEnv`, `_collect_coins`, `coins_got`, `stomps`) |
| `lab.brain` | the neural network (`Brain.genome`, `from_genome`) |
| `lab.evolution` | the genetic algorithm: population, generations |
| `lab.fitness` | the reward function |

## 2. Where the message is hidden: `lab.fitness`

The constant blob of the `lab.fitness` module contains:

```
_BASIS, _spread, TIME_COST, PROGRESS, coins_taken, _SIGN, COIN_WEIGHT,
DEATH, WIN, _terms, COIN_SITES, COIN_ROW, reward
131, 7, 1048575 (= 0xFFFFF, a 20-bit mask)
1.0, 0.01, 25.0, 0.0, 150.0
919247
```

Interpretation:
- the reward is built from progress, time, death, winning (WIN = 150) and a coin term (`COIN_WEIGHT`);
- each coin has a **sign** (`_SIGN`), derived from a **20-bit** value;
- the level has exactly **20 coins**, all identical in appearance.

So some coins are **rewarded** and others are **penalised**. A fully trained agent learns to:
- jump for the coins with a positive sign, even though it doesn't need them to finish the level;
- run past the coins with a negative sign, even when they would be easy to take.

This is the "habit" from the story: *"he goes out of his way for things he should walk past, and walks past things he should want"*.

## 3. Running the application

- The application was run locally (Linux: `chmod +x marathon-lab-linux-x86_64`).
- The population starts random and learns the level in real time.
- The simulation speed was set to maximum for training.
- After a few hundred generations, the best agent consistently reaches the flagpole.
- Training continued until the best agent's behaviour stopped changing from one generation to the next.

Then, in **BEST ONLY** mode at low speed, I checked for each of the 20 coins whether the agent takes it or leaves it. The pattern was identical from run to run.

## 4. The pattern and the decoding

The coins in level order, left to right (● taken, ○ skipped):

```
1-5      6-10     11-15    16-20
● ○ ● ○ ○  ○ ○ ○ ○ ●  ○ ● ● ● ○  ○ ● ○ ○ ○
```

Treat *taken* = 1 and *skipped* = 0, and split the 20 bits into 4 groups of 5 bits, one letter A–Z per group (A = 1):

| Bits | Value | Letter |
| --- | --- | --- |
| `10100` | 20 | **T** |
| `00001` | 1 | **A** |
| `01110` | 14 | **N** |
| `01000` | 8 | **H** |

The result is **TANH**: the hyperbolic tangent, the "sister" activation function of the sigmoid. It matches the flag's prefix.

**Flag: `SIGMOID_TANH`**
