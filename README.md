# Aviation Accident Text Similarity

An exploratory information-retrieval project that uses text similarity to find historical aircraft-accident records with narratives resembling a selected case.

This repository accompanies the course analysis, [“Finding Twin Disasters: How Text Similarity Helps Investigators Rewind Past Air Crashes”](https://medium.com/inst414-data-science-tech/finding-twin-disasters-how-text-similarity-helps-investigators-rewind-past-air-crashes-7b6d77eb993c). Similarity is not evidence that two accidents shared a cause.

## What it does

The script combines each record’s summary with available operator, aircraft-type, and route fields, represents the text with TF–IDF, then ranks other records by cosine similarity for three example cases: US Airways Flight 1549, Malaysia Airlines Flight 17, and Lion Air Flight 610.

~~~mermaid
flowchart LR
    A["Kaggle accident CSV"] --> B["Prepare narrative and metadata text"]
    B --> C["TF–IDF vectors"]
    C --> D["Cosine similarity to example cases"]
    D --> E["Ranked CSV, JSON, and chart"]
~~~

## Data

The repository includes the historical CSV used for the class project:

- Kaggle dataset: [Airplane Crashes Since 1908](https://www.kaggle.com/datasets/saurograndi/airplane-crashes-since-1908)
- Fields used when available: date, summary, operator, aircraft type, route, location, flight number, fatalities, and people aboard.
- Consult the Kaggle dataset page for its current attribution and usage terms. The archive may contain incomplete, inconsistent, or outdated records.

## Run it

Use Python 3.10 or newer.

~~~bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python build_similarity.py
~~~

By default, the script reads Airplane_Crashes_and_Fatalities_Since_1908.csv from the current directory and writes results to outputs/. To specify paths:

~~~bash
python build_similarity.py --input path/to/accidents.csv --output-dir outputs --top-n 10
~~~

Options: --input for input CSV; --output-dir for the result directory; --top-n for matches per case (default 10); and --min-df for minimum TF–IDF document frequency (default 2).

## Outputs

For each example case, a run creates outputs/<case>_matches.csv, outputs/<case>_matches.json, and outputs/<case>_similarity.png. The files are generated from the CSV at run time; result values are not hard-coded in this README.

## Method and interpretation

TF–IDF downweights terms that appear in many records and emphasizes terms that distinguish a narrative. Cosine similarity ranks records by similarity of those weighted text vectors. This is a text-retrieval baseline: a higher score means the selected fields share more weighted terms under this representation. It does not measure physical similarity, accident severity, causality, or safety risk.

The original analysis notes limits in the archive, including short or missing older narratives, inconsistent wording, and uneven coverage. Results should be checked against the underlying record and authoritative investigation reports before drawing conclusions. This project is not for operational or investigative decision-making.

## Repository contents

- build_similarity.py: reproducible command-line workflow
- quickpeek.py: original exploratory data-inspection script
- Airplane_Crashes_and_Fatalities_Since_1908.csv: source dataset copy

## Citation

If you reuse the data or analysis, cite the Kaggle dataset and the linked course article. The course report describes the original analysis and its limitations; this repository is an organized implementation of that exploratory workflow.
