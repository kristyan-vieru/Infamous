import unicodedata
from collections import Counter
import pandas as pd

from pathlib import Path

csv_path = Path(__file__).parent / 'routes.csv'
df = pd.read_csv(csv_path)

fi_sv_map = {
    'abo': 'turku',
    'alavo': 'alavus',
    'birkala': 'pirkkala',
    'bjorneborg': 'pori',
    'borga': 'porvoo',
    'brahestad': 'raahe',
    'esbo': 'espoo',
    'fredrikshamn': 'hamina',
    'grankulla': 'kauniainen',
    'hango': 'hanko',
    'helsingfors': 'helsinki',
    'hogfors': 'karkkila',
    'hyvinge': 'hyvinkaa',
    'idensalmi': 'iisalmi',
    'ikalis': 'ikaalinen',
    'ilmola': 'ilmajoki',
    'inga': 'inkoo',
    'jakobstad': 'pietarsaari',
    'kajana': 'kajaani',
    'karleby': 'kokkola',
    'kasko': 'kaskinen',
    'kervo': 'kerava',
    'keuru': 'keuruu',
    'kimitoon': 'kemionsaari',
    'korsholm': 'mustasaari',
    'kristinestad': 'kristiinankaupunki',
    'kronoby': 'kruunupyy',
    'kumo': 'kokemaki',
    'kyrkslatt': 'kirkkonummi',
    'lahtis': 'lahti',
    'lappo': 'lapua',
    'larsmo': 'luoto',
    'lojo': 'lohja',
    'lovisa': 'loviisa',
    'lundo': 'lieto',
    'malax': 'maalahti',
    'nadendal': 'naantali',
    'narpes': 'narpio',
    'nykarleby': 'uusikaarlepyy',
    'nystad': 'uusikaupunki',
    'pargas': 'parainen',
    'raseborg': 'raasepori',
    'raumo': 'rauma',
    'reso': 'raisio',
    's:t karins': 'kaarina',
    's:t michel': 'mikkeli',
    'sibbo': 'sipoo',
    'sjundea': 'siuntio',
    'tammerfors': 'tampere',
    'tavastehus': 'hameenlinna',
    'tornea': 'tornio',
    'traskanda': 'jarvenpaa',
    'tusby': 'tuusula',
    'uleaborg': 'oulu',
    'ulvsby': 'ulvila',
    'vanda': 'vantaa',
    'vasa': 'vaasa',
    'vichtis': 'vihti',
    'villmanstrand': 'lappeenranta',
    'virmo': 'mynamaki',
    'vora': 'voyri',
}


def clean_town(name: str) -> str:
    s = name.strip().rstrip('.').strip().lower()
    s = ''.join(
        c for c in unicodedata.normalize('NFD', s) if unicodedata.category(c) != 'Mn'
    )
    return fi_sv_map.get(s, s)


df['u'] = df['from_town'].apply(clean_town)
df['v'] = df['to_town'].apply(clean_town)

# Legături unice neorientate
unique_edges = {tuple(sorted((u, v))) for u, v in zip(df['u'], df['v']) if u != v}
all_towns = {town for edge in unique_edges for town in edge}

assert len(all_towns) == 116
assert len(unique_edges) == 448

degrees = Counter()
for u, v in unique_edges:
    degrees[u] += 1
    degrees[v] += 1

top_towns = degrees.most_common()
word = ''.join(town[0].upper() for town, _ in top_towns[:7])
print(f'SIGMOID_{word}')