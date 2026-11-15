"""Autonomous tournament agent and Homeward Star Chart decoder for Island Duel."""

import argparse
import json
import math
from pathlib import Path

BOARD_SIZE = 15
NUM_CELLS = BOARD_SIZE * BOARD_SIZE
CENTER_R, CENTER_C = 7.0, 7.0
VIGENERE_KEY = "FAAVAEILEATUASAMOA"

# Precompute orthogonal neighbors for fast lookup
NEIGHBORS = []
for idx in range(NUM_CELLS):
    r, c = divmod(idx, BOARD_SIZE)
    nbrs = []
    if r > 0:
        nbrs.append(idx - BOARD_SIZE)
    if r < BOARD_SIZE - 1:
        nbrs.append(idx + BOARD_SIZE)
    if c > 0:
        nbrs.append(idx - 1)
    if c < BOARD_SIZE - 1:
        nbrs.append(idx + 1)
    NEIGHBORS.append(tuple(nbrs))


def reset_agent():
    """Reset per-game agent state before each match."""
    pass


def choose_action(state):
    """Select the highest-value legal action or None to rest."""
    legal_actions = state["legal_actions"]
    cell_actions = [a for a in legal_actions if a is not None]
    if not cell_actions:
        return None

    seat = state["seat"]
    opp = 1 - seat
    my_energy = state["energy"][seat]
    opp_energy = state["energy"][opp]
    owners = state["owners"]
    weights = state["weights"]
    costs = state["costs"]
    visible = state["visible"]
    actions_remaining = state["actions_remaining"]
    profile = state.get("opponent_profile", 0)

    # Track participant turn progress (1..128)
    # Total game length is 256 half-moves (128 participant decisions)
    participant_turn = 128 - (actions_remaining // 2)
    is_exploration_phase = participant_turn <= 90
    is_endgame_phase = actions_remaining <= 70  # Last ~35 participant actions

    # Profile-specific tactical adjustments
    aggression_mult = 1.12 if profile == 1 else (0.95 if profile == 2 else 1.0)
    reserve_threshold = 4 if not is_endgame_phase else 2

    best_action = None
    best_efficiency = -1e9
    best_raw_gain = 0.0

    for cell in cell_actions:
        owner = owners[cell]
        weight = weights[cell]
        base_cost = costs[cell]

        if owner == opp:
            # Capturing an enemy tile swings score margin by 2 * weight
            energy_cost = base_cost + 2
            score_swing = 2.0 * weight * aggression_mult
            is_capture = True
        else:
            # Claiming a neutral tile increases score margin by 1 * weight
            energy_cost = base_cost
            score_swing = 1.0 * weight
            is_capture = False

        if energy_cost <= 0 or energy_cost > my_energy:
            continue

        # 1. Exploration bonus (turns 1-90): count adjacent hidden tiles (-3 or not visible)
        fog_bonus = 0.0
        if is_exploration_phase and not is_endgame_phase:
            hidden_adj = sum(
                1 for n in NEIGHBORS[cell] if not visible[n] or owners[n] == -3
            )
            fog_bonus = 0.45 * hidden_adj

        # 2. Center control bonus: tiles closer to (7, 7) are strategically stronger
        r, c = divmod(cell, BOARD_SIZE)
        dist_center = math.hypot(r - CENTER_R, c - CENTER_C)
        max_dist = math.hypot(7.0, 7.0)
        center_bonus = 0.65 * (1.0 - dist_center / max_dist)

        # 3. Connectivity / frontier support bonus
        friendly_adj = sum(1 for n in NEIGHBORS[cell] if owners[n] == seat)
        frontier_bonus = 0.15 * friendly_adj

        # 4. Recapture risk penalty: check if opponent can immediately afford to recapture
        # After we take `cell`, opponent's recapture cost will be `base_cost + 2`
        recapture_cost = base_cost + 2
        recapture_penalty = 0.0
        opp_adjacent = any(owners[n] == opp for n in NEIGHBORS[cell])
        # Enemy energy after resting could reach min(9, opp_energy + 3)
        likely_opp_energy = opp_energy if opp_energy >= recapture_cost else min(9, opp_energy + 3)

        if opp_adjacent and likely_opp_energy >= recapture_cost:
            # High chance the opponent takes it right back next turn
            recapture_penalty = 1.35 * weight
        elif not opp_adjacent and likely_opp_energy >= recapture_cost:
            # Check 2-step threat if opponent has high energy
            two_step_threat = any(
                owners[n] == -1 and (costs[n] + recapture_cost) <= opp_energy
                for n in NEIGHBORS[cell]
            )
            if two_step_threat:
                recapture_penalty = 0.65 * weight

        # 5. Reserve preservation penalty when spending down to near-zero energy
        remaining_after = my_energy - energy_cost
        reserve_penalty = 0.0
        if remaining_after < 2 and not is_endgame_phase:
            reserve_penalty = 0.45 * (2 - remaining_after)

        net_value = (
            score_swing
            + fog_bonus
            + center_bonus
            + frontier_bonus
            - recapture_penalty
            - reserve_penalty
        )
        efficiency = net_value / energy_cost

        if efficiency > best_efficiency:
            best_efficiency = efficiency
            best_action = cell
            best_raw_gain = score_swing

    # Energy Reserve Principle: rest to restore +3 (up to cap 9) if energy is low
    # unless an exceptionally high-value capture or tile is available right now.
    if best_action is None:
        return None

    if my_energy <= reserve_threshold and my_energy <= 6 and actions_remaining > 6:
        # Allow spending low energy only if the immediate swing or efficiency is high
        if best_raw_gain < 7.0 and best_efficiency < 2.2:
            return None

    return best_action


def vigenere_decrypt(ciphertext: str, key: str) -> str:
    """Decrypt uppercase alphabetic ciphertext with a repeating Vigenere key."""
    plaintext = []
    key_len = len(key)
    for i, ch in enumerate(ciphertext):
        c_val = ord(ch) - ord("A")
        k_val = ord(key[i % key_len]) - ord("A")
        p_val = (c_val - k_val) % 26
        plaintext.append(chr(p_val + ord("A")))
    return "".join(plaintext)


def decode_star_chart(chart_path: str | Path) -> dict:
    """
    Order the 5 Southern Cross guide stars in Greek astronomical order
    (Alpha, Beta, Gamma, Delta, Epsilon Crucis), attach companion stars
    by increasing Euclidean distance to their nearest guide star,
    and decrypt the resulting 17-letter ciphertext.
    """
    chart = json.loads(Path(chart_path).read_text(encoding="utf-8"))
    stars = chart["stars"]

    # As defined in replay.py: guide stars have size > 6, companions have size <= 6
    guides = [s for s in stars if s["size"] > 6]
    companions = [s for s in stars if s["size"] <= 6]

    if len(guides) != 5:
        raise ValueError(f"Expected 5 guide stars (Crux), found {len(guides)}")

    # Identify the 5 stars of Crux by SVG coordinates (y increases downward):
    # Gamma (Gacrux): top (smallest y)
    # Alpha (Acrux): bottom (largest y)
    # Beta (Mimosa): left-most (smallest x)
    # Delta (Imai): right-most (largest x)
    # Epsilon (Ginan): remaining interior star
    gamma = min(guides, key=lambda s: s["y"])
    alpha = max(guides, key=lambda s: s["y"])
    beta = min(guides, key=lambda s: s["x"])
    delta = max(guides, key=lambda s: s["x"])
    assigned = {id(alpha), id(beta), id(gamma), id(delta)}
    epsilon = next(s for s in guides if id(s) not in assigned)

    ordered_guides = [alpha, beta, gamma, delta, epsilon]

    # Group each companion star with its nearest guide star, sorted closest-first
    grouped = {i: [] for i in range(5)}
    for comp in companions:
        nearest_idx = min(
            range(5),
            key=lambda i: math.hypot(
                comp["x"] - ordered_guides[i]["x"],
                comp["y"] - ordered_guides[i]["y"],
            ),
        )
        dist = math.hypot(
            comp["x"] - ordered_guides[nearest_idx]["x"],
            comp["y"] - ordered_guides[nearest_idx]["y"],
        )
        grouped[nearest_idx].append((dist, comp))

    ordered_letters = []
    for i, guide in enumerate(ordered_guides):
        ordered_letters.append(guide["text"])
        for _, comp in sorted(grouped[i], key=lambda item: item[0]):
            ordered_letters.append(comp["text"])

    ciphertext = "".join(ordered_letters)
    plaintext = vigenere_decrypt(ciphertext, VIGENERE_KEY)
    return {
        "ciphertext": ciphertext,
        "plaintext": plaintext,
        "flag": f"SIGMOID_{plaintext}",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default="attempt-1.json",
        help="Output JSON path for the 512-game evaluation session",
    )
    parser.add_argument(
        "--decode-chart",
        type=str,
        default=None,
        help="Optional path to an existing .chart.json file to decode directly",
    )
    args = parser.parse_args()

    if args.decode_chart:
        result = decode_star_chart(args.decode_chart)
        print(json.dumps(result, indent=2))
        return

    from evaluate import evaluate

    summary = evaluate(__file__, args.output)
    if summary.get("qualified"):
        chart_path = Path(args.output).with_suffix(".chart.json")
        result = decode_star_chart(chart_path)
        print("Ciphertext:", result["ciphertext"])
        print("Plaintext :", result["plaintext"])
        print("FLAG      :", result["flag"])


if __name__ == "__main__":
    main()