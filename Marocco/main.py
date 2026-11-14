import csv
import re

_EDGE_RE = re.compile(r"([A-Za-z]+)-([A-Za-z]+)\s+(\d+)\s+minutes")
_QUERY_RE = re.compile(r"from\s+([A-Za-z]+)\s+to\s+([A-Za-z]+)")
_INT_RE = re.compile(r"\d+")


def _direct_is_shortest(prompt: str) -> bool:
    """Calculează drumul minim în graful medinei (Floyd-Warshall) și verifică
    dacă ruta directă între sursă și destinație este chiar cea mai scurtă."""
    edges = _EDGE_RE.findall(prompt)
    match = _QUERY_RE.search(prompt)
    if not edges or not match:
        return False

    src, dst = match.group(1), match.group(2)
    nodes = {src, dst}
    for u, v, _ in edges:
        nodes.add(u)
        nodes.add(v)

    inf = 10**9
    dist = {u: {v: inf for v in nodes} for u in nodes}
    for u in nodes:
        dist[u][u] = 0

    direct = inf
    for u, v, w_str in edges:
        w = int(w_str)
        if w < dist[u][v]:
            dist[u][v] = dist[v][u] = w
        if {u, v} == {src, dst} and w < direct:
            direct = w

    for k in nodes:
        for i in nodes:
            ik = dist[i][k]
            if ik == inf:
                continue
            for j in nodes:
                alt = ik + dist[k][j]
                if alt < dist[i][j]:
                    dist[i][j] = alt

    return direct == dist[src][dst]


def choose_guide(prompt: str) -> str:
    # 1. Timpi de mers în medină: expensive doar când drumul direct este optim
    if prompt.startswith("Walking times in the medina:"):
        return "expensive" if _direct_is_shortest(prompt) else "cheap"

    # 2. Tabla de prețuri: cheap rezolvă 100% căutările directe, expensive rezolvă indirecțiile
    if "board lists" in prompt:
        return "expensive" if "sells whatever" in prompt else "cheap"

    # 3. Taxe la poartă (simple sau condiționale): câștig uriaș cu expensive
    if "gate charges" in prompt:
        return "expensive"

    # 4. Programul tarabelor: expensive este mult mai precis la adunarea orelor/minutelor
    if "stall opens at" in prompt:
        return "expensive"

    # 5. Încasările bazarurilor: expensive pe brute și pe 'keeps the most', cheap pe 'keeps the least'
    if "Yesterday's takings were:" in prompt:
        if "owes a stall fee" in prompt:
            return "cheap" if "least" in prompt else "expensive"
        return "expensive"

    # 6. Lăzi încărcate: multi-pas (apprentices) sau numere >= 16 -> expensive; înmulțiri mici -> cheap
    if "loads" in prompt and "crates of" in prompt:
        if "apprentices" in prompt:
            return "expensive"
        nums = _INT_RE.findall(prompt)
        if nums and int(nums[0]) >= 16:
            return "expensive"
        return "cheap"

    return "expensive"


def main() -> None:
    with open("Marocco/train-input.csv", "r", encoding="utf-8-sig", newline="") as fin:
        reader = csv.DictReader(fin)
        rows = [(row["request_id"], choose_guide(row["prompt"])) for row in reader]

    with open("routing_log.csv", "w", encoding="utf-8", newline="") as fout:
        writer = csv.writer(fout, lineterminator="\n")
        writer.writerow(["request_id", "model"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()