import os
import json
import cv2
import numpy as np

def load_strips(input_dir="input"):
    strips = {}
    for filename in os.listdir(input_dir):
        if filename.lower().endswith(".png"):
            path = os.path.join(input_dir, filename)
            img = cv2.imread(path)
            if img is not None:
                strips[filename] = img
    return strips

def compute_edge_cost(strip1, strip2):
    right_edge = strip1[:, -1].astype(float)
    left_edge = strip2[:, 0].astype(float)
    return np.sum(np.abs(right_edge - left_edge))

def solve_order(strips):
    filenames = list(strips.keys())
    n = len(filenames)
    if n == 0:
        return []

    costs = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                costs[i, j] = float('inf')
            else:
                costs[i, j] = compute_edge_cost(strips[filenames[i]], strips[filenames[j]])

    # Find the strip with the lowest total incoming cost (the true left edge)
    incoming_costs = np.sum(costs, axis=0)
    current = int(np.argmin(incoming_costs))

    visited = [False] * n
    path = [current]
    visited[current] = True

    for _ in range(n - 1):
        next_node = -1
        min_cost = float('inf')
        for j in range(n):
            if not visited[j]:
                cost = costs[path[-1], j]
                if cost < min_cost:
                    min_cost = cost
                    next_node = j
        if next_node != -1:
            visited[next_node] = True
            path.append(next_node)
        else:
            break

    # If the image was wrapped, we can roll the path so it starts at the true border
    # Look for the maximum jump in cost to break the loop if it wrapped around
    path_costs = [costs[path[i], path[i+1]] for i in range(len(path)-1)]
    if path_costs:
        max_jump_idx = int(np.argmax(path_costs))
        # If the worst connection is at the end/beginning loop, re-index the path
        if max_jump_idx < len(path) - 1:
            path = path[max_jump_idx+1:] + path[:max_jump_idx+1]

    return [filenames[i] for i in path]

def main():
    input_dir = "input"
    strips = load_strips(input_dir)
    ordered_filenames = solve_order(strips)
    ordered_imgs = [strips[name] for name in ordered_filenames]
    
    reconstructed_image = np.hstack(ordered_imgs)
    cv2.imwrite("reconstructed_image.png", reconstructed_image)
    
    with open("reconstructed_order.json", "w") as f:
        json.dump(ordered_filenames, f, indent=4)

if __name__ == "__main__":
    main()