# FLOW-Transformer

FLOW-Transformer is a hyperbolic Transformer framework for graph node classification and cancer data analysis.

## Project Structure

```text
FLOW-Transformer/
├── framework.png                    # Model architecture
├── yunxing\\\_medium.py                # One-click startup script
├── requirements.txt                 # Python dependencies
├── data/                            # Dataset directory
└── medium/
    ├── main\\\_new4\\\_生物学分析.py       # Cancer dataset analysis
    └── main\\\_new2.py                 # Simplified version for other datasets
```

## Framework

!\[FLOW-Transformer Framework](framework.png)

## Installation

```bash
pip install -r requirements.txt
```

## Dataset

Place all datasets in the `data/` directory.

```text
data/
```

## Usage

### One-Click Startup

```bash
python yunxing\\\_medium.py
```

The `yunxing\\\_medium.py` script automatically starts the cancer dataset experiment and biological analysis.

### Cancer Dataset Analysis

Use `main\\\_new4\\\_生物学分析.py` to run experiments and biological analysis on the cancer dataset.

```bash
cd medium
python main\\\_new4\\\_生物学分析.py --dataset cancer --data\\\_dir ../data
```

### Other Dataset Experiments

Use `main\\\_new2.py` as the simplified version for experiments on other datasets.

```bash
cd medium
python main\\\_new2.py --dataset cora --data\\\_dir ../data
```

Replace `cora` with the name of the dataset you want to use.



