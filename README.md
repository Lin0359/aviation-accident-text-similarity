# Aviation Accident Text Similarity

An exploratory information-retrieval project that ranks historical aircraft-accident records by how closely their available narratives resemble a selected case.

This repository accompanies the course analysis, [“Finding Twin Disasters: How Text Similarity Helps Investigators Rewind Past Air Crashes”](https://medium.com/inst414-data-science-tech/finding-twin-disasters-how-text-similarity-helps-investigators-rewind-past-air-crashes-7b6d77eb993c). Text similarity is not evidence that two accidents shared a cause.

## What it does

The script combines each record’s summary with available operator, aircraft-type, and route fields. It represents those fields with TF–IDF and ranks other records by cosine similarity for three example cases: US Airways Flight 1549, Malaysia Airlines Flight 17, and Lion Air Flight 610.

```mermaid
flowchart LR
    A["Kaggle accident CSV"] --> B["Prepare narrative and metadata text"]
    B --> C["TF–IDF vectors"]
    C --> D["Cosine similarity to example cases"]
    D --> E["Ranked CSV, JSON, and chart"]
```

## Data

The repository includes the historical CSV used for the class project: [Airplane Crashes Since 1908 on Kaggle](https://www.kaggle.com/datasets/saurograndi/airplane-crashes-since-1908). The workflow uses fields when available, including date, summary, operator, aircraft type, route, location, flight number, fatalities, and people aboard. Consult the Kaggle page for current attribution and usage terms. The archive may contain incomplete, inconsistent, or outdated records.

## Run it

Use Python 3.10 or newer. From the repository directory:

```bash
python -m venv .venv
python -m pip install -r requirements.txt
python build_similarity.py
```

Activate the virtual environment before installing dependencies: `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS/Linux.

By default, the script reads `Airplane_Crashes_and_Fatalities_Since_1908.csv` from the current directory and writes results to `outputs/`. To specify paths or options:

```bash
python build_similarity.py --input path/to/accidents.csv --output-dir outputs --top-n 10
```

Options include `--input`, `--output-dir`, `--top-n` (matches per case; default 10), and `--min-df` (minimum TF–IDF document frequency; default 2).

## Outputs

For each case key (`hudson_ditching`, `mh17`, and `lion_air_610`), a run creates matching `_matches.csv`, `_matches.json`, and `_similarity.png` files inside `outputs/`. The files are generated from the CSV at run time; result values are not hard-coded in this README.

## Method and interpretation

TF–IDF downweights terms that appear in many records and emphasizes terms that distinguish a narrative. Cosine similarity ranks records by similarity of those weighted text vectors. A higher score means the selected fields share more weighted terms under this representation. It does not measure physical similarity, accident severity, causality, or safety risk.

The original analysis notes limits in the archive, including short or missing older narratives, inconsistent wording, and uneven coverage. Check promising matches against the underlying record and authoritative investigation reports before drawing conclusions. This project is not for operational or investigative decision-making.

## Repository contents

- `build_similarity.py`: reproducible command-line workflow
- `quickpeek.py`: original exploratory data-inspection script
- `Airplane_Crashes_and_Fatalities_Since_1908.csv`: source dataset copy
- `requirements.txt`: Python dependencies

## Citation

If you reuse the data or analysis, cite the Kaggle dataset and the linked course article. The repository organizes the original exploratory workflow; it does not replace the source records or official investigation findings.
