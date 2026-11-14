import re
from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np

def parse_temp(group):
    sign = -1 if group[1] == '1' else 1
    return sign * int(group[2:]) / 10.0

def parse_pressure(group):
    val = int(group[1:]) / 10.0
    return 1000.0 + val if val < 500 else 900.0 + val

def check_messages(filename="Antarctica1/messages.txt"):
    with open(filename, "r") as f:
        lines = [line.strip() for line in f if line.strip()]

    records = []
    for line in lines:
        parts = line.split()
        obs_id = parts[0]
        date_str = parts[1]
        hour_str = parts[2].replace("Z", "")
        raw_msg = " ".join(parts[3:])
        records.append({
            "id": obs_id,
            "date": date_str,
            "hour": int(hour_str),
            "raw": raw_msg,
            "corrupt": False,
            "reasons": []
        })

    # Pasul 1: Verificări sintactice și intra-mesaj
    for r in records:
        raw = r["raw"]
        if not raw.endswith("="):
            r["corrupt"] = True
            r["reasons"].append("Missing '='")
            continue

        groups = raw[:-1].split()
        if len(groups) < 9:
            r["corrupt"] = True
            r["reasons"].append("Truncated message")
            continue

        # Verificare caractere valide (doar cifre, '/' și 'AAXX')
        for g in groups[1:]:
            if not re.match(r'^[0-9/]{3,5}$', g):
                r["corrupt"] = True
                r["reasons"].append(f"Invalid chars in {g}")

        if r["corrupt"]:
            continue

        # Verificare AAXX YYGGi IIiii
        yyggi = groups[1]
        expected_yy = r["date"].split("-")[2]
        expected_gg = f"{r['hour']:02d}"
        if yyggi[:2] != expected_yy or yyggi[2:4] != expected_gg or yyggi[4] != '1':
            r["corrupt"] = True
            r["reasons"].append("Header mismatch")

        if groups[2] != "89624":
            r["corrupt"] = True
            r["reasons"].append("Invalid station ID")

        # Secțiunea 1
        irixhvv = groups[3]
        nddff = groups[4]
        g_temp = groups[5]
        g_dewp = groups[6]
        g_pstn = groups[7]
        g_pmsl = groups[8]
        g_tend = groups[9]

        # Verificare iRixhVV și VV
        ix = irixhvv[1]
        vv = irixhvv[3:5]
        if vv != "//" and 51 <= int(vv) <= 55:
            r["corrupt"] = True
            r["reasons"].append("Invalid VV range")

        # Verificare Nddff
        n_cover = nddff[0]
        dd = int(nddff[1:3])
        ff = int(nddff[3:5])
        if dd > 36 or (dd == 0 and ff > 0) or (dd > 0 and ff == 0):
            r["corrupt"] = True
            r["reasons"].append(f"Invalid wind {nddff}")

        # Temperatură și punct de rouă
        if not (g_temp.startswith("1") and g_dewp.startswith("2")):
            r["corrupt"] = True
            r["reasons"].append("Missing T/Td group")
            continue

        temp = parse_temp(g_temp)
        dewp = parse_temp(g_dewp)
        r["temp"] = temp
        r["dewp"] = dewp
        if dewp > temp + 0.05:
            r["corrupt"] = True
            r["reasons"].append(f"Td ({dewp}) > T ({temp})")

        # Presiune stație vs nivelul mării
        pstn = parse_pressure(g_pstn)
        pmsl = parse_pressure(g_pmsl)
        r["pstn"] = pstn
        r["pmsl"] = pmsl
        diff_p = round(pmsl - pstn, 1)
        if not (5.2 <= diff_p <= 6.0):
            r["corrupt"] = True
            r["reasons"].append(f"Abnormal P diff: {diff_p}")

        # Tendință barometrică
        r["tend_a"] = int(g_tend[1])
        r["tend_ppp"] = int(g_tend[2:5]) / 10.0

        # Grupuri opționale Secțiunea 1 și Secțiunea 3
        sec1_rest = groups[10:]
        sec3 = []
        if "333" in sec1_rest:
            idx_333 = sec1_rest.index("333")
            sec3 = sec1_rest[idx_333 + 1:]
            sec1_rest = sec1_rest[:idx_333]

        has_7 = any(g.startswith("7") for g in sec1_rest)
        has_8 = any(g.startswith("8") for g in sec1_rest)

        if (ix == '1' and not has_7) or (ix == '3' and has_7):
            r["corrupt"] = True
            r["reasons"].append("ix vs group 7 mismatch")

        if n_cover in "12345678" and not has_8:
            r["corrupt"] = True
            r["reasons"].append("N vs group 8 mismatch")
        if n_cover in "09/" and has_8:
            r["corrupt"] = True
            r["reasons"].append("Unexpected group 8")

        # Verificare Secțiunea 3 (extreme și rafale)
        for g in sec3:
            if g.startswith("1"):
                r["tmax12"] = parse_temp(g)
            elif g.startswith("2"):
                r["tmin12"] = parse_temp(g)
            elif g.startswith("910") or g.startswith("911"):
                gust = int(g[3:5])
                if gust < ff:
                    r["corrupt"] = True
                    r["reasons"].append(f"Gust {gust} < wind {ff}")

    # Pasul 2: Verificări temporale (continuitate)
    for i, r in enumerate(records):
        if "temp" not in r:
            continue

        # Salturi bruște de temperatură față de vecinii valizi
        if 0 < i < len(records) - 1:
            prev_t = records[i-1].get("temp")
            next_t = records[i+1].get("temp")
            if prev_t is not None and next_t is not None:
                if abs(r["temp"] - prev_t) > 9.0 and abs(r["temp"] - next_t) > 9.0:
                    r["corrupt"] = True
                    r["reasons"].append("Temperature spike")

        # Tendință barometrică vs diferența de presiune la 3h
        if i > 0 and "pstn" in records[i-1] and not records[i-1]["corrupt"] and not r["corrupt"]:
            actual_diff = round(r["pstn"] - records[i-1]["pstn"], 1)
            a = r["tend_a"]
            ppp = r["tend_ppp"]
            expected_diff = ppp if a in [0, 1, 2, 3] else (0.0 if a == 4 else -ppp)
            if abs(actual_diff - expected_diff) > 0.25:
                r["corrupt"] = True
                r["reasons"].append(f"Tendency mismatch: actual {actual_diff}, reported {expected_diff}")

        # Extreme pe 12 ore (la 00Z și 12Z)
        if r["hour"] in [0, 12] and i >= 4 and not r["corrupt"]:
            window_temps = [records[j]["temp"] for j in range(i-4, i+1) 
                            if "temp" in records[j] and not records[j]["corrupt"]]
            if "tmax12" in r and window_temps:
                if r["tmax12"] < max(window_temps) - 0.1:
                    r["corrupt"] = True
                    r["reasons"].append("Tmax12 < observed T")
            if "tmin12" in r and window_temps:
                if r["tmin12"] > min(window_temps) + 0.1:
                    r["corrupt"] = True
                    r["reasons"].append("Tmin12 > observed T")

    # Construirea grilei pentru panoul de perete
    days = sorted(list(set(r["date"] for r in records)))
    hours = [0, 3, 6, 9, 12, 15, 18, 21]
    grid = np.zeros((len(hours), len(days)))

    for r in records:
        if r["corrupt"]:
            col = days.index(r["date"])
            row = hours.index(r["hour"])
            grid[row, col] = 1

    # Afișare în terminal (ASCII art)
    for row_idx, h in enumerate(hours):
        line_str = "".join("#" if grid[row_idx, col_idx] == 1 else "." for col_idx in range(len(days)))
        print(f"{h:02d}Z | {line_str}")

    # Generare grafic
    plt.figure(figsize=(20, 3))
    plt.imshow(grid, cmap="binary", aspect="auto")
    plt.yticks(range(len(hours)), [f"{h:02d}Z" for h in hours])
    plt.xlabel("Zile (1987-03-07 -> 1987-07-18)")
    plt.ylabel("Ora UTC")
    plt.title("Panoul de perete al operatorului radio - Mesaje corupte")
    plt.tight_layout()
    plt.savefig("panou_operator.png", dpi=200)

if __name__ == "__main__":
    check_messages()