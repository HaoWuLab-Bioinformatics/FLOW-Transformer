# FLOW-Transformer

FLOW-Transformer is a hyperbolic Transformer framework for graph node classification and cancer data analysis.

## Project Structure

```text
FLOW-Transformer/
├── framework.png                    # Model architecture
├── yunxing\_medium.py                # One-click startup script
├── requirements.txt                 # Python dependencies
├── data/                            # Dataset directory
└── medium/
    ├── main new4\_生物学分析.py       # Cancer dataset analysis
    └── main new2.py                 # Simplified version for other datasets
```


## Framework

![FLOW-Transformer Framework](https://raw.githubusercontent.com/HaoWuLab-Bioinformatics/FLOW-Transformer/master/framework.png)


## Installation

```bash
pip install -r requirements.txt
```

## Dataset

Place all datasets in the `data/` directory.

```text
data/
```

The cancer dataset is too large to be included in this repository. Please download the **DepMap Public 25Q3** dataset from the official DepMap portal:

https://depmap.org/portal/data_page/?tab=allData

On the download page, select **DepMap Public 25Q3**, download the required files (such as `Model.csv`), and place them in the `data/` directory.


## Usage

### One-Click Startup

```bash
python yunxing\_medium.py
```

The `yunxing\_medium.py` script automatically starts the cancer dataset experiment and biological analysis.

### Cancer Dataset Analysis

Use `main\_new4\_生物学分析.py` to run experiments and biological analysis on the cancer dataset.

```bash
cd medium
python main\_new4\_生物学分析.py --dataset cancer --data dir ../data
```

### Other Dataset Experiments

Use `main new2.py` as the simplified version for experiments on other datasets.

```bash
cd medium
python main\_new2.py --dataset cora --data dir ../data
```

Replace `cora` with the name of the dataset you want to use.



