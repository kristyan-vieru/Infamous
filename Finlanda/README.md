# Finnish Towns Route Analyzer

A lightweight Python script designed to parse, clean, and analyze geographical route data between towns in Finland, specifically handling bilingual name variations (Finnish and Swedish).

## Overview

The script processes a dataset of routes (`routes.csv`), standardizes town names (removing diacritics, handling abbreviations, and mapping Swedish place names to their Finnish equivalents), and builds an undirected graph network to compute graph statistics such as unique connections and town degrees.

## Features

- **Robust Data Cleaning:** 
  - Trims whitespace and punctuation.
  - Normalizes Unicode characters to remove diacritics (e.g., umlauts).
  - Converts names to lowercase for uniform comparison.
- **Bilingual Name Mapping:** Translates common Swedish town names used in historical or alternative contexts (e.g., *Abo* $\to$ *turku*, *Helsingfors* $\to$ *helsinki*) to their standardized Finnish forms.
- **Graph Network Analysis:** 
  - Extracts unique undirected edges (routes).
  - Computes vertex degrees to determine the most connected towns.
  - Asserts data integrity based on expected node and edge counts.

## Requirements

- Python 3.x
- Libraries:
  - `pandas`
  - `pathlib` (standard library)
  - `unicodedata` (standard library)
  - `collections` (standard library)

## Installation & Usage

1. Ensure Python and the required dependencies are installed:
   ```bash
   pip install pandas
   ```
2. Place your `routes.csv` file in the same directory as `main.py`. The CSV file is expected to contain at least the columns `from_town` and `to_town`.
3. Run the script:
   ```bash
   python main.py
   ```