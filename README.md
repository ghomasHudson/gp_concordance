# Predicting Transitional Care Breakdown from Discharge Requests Using Large Language Models
> Predicting GP U+E test concordance from discharge summaries

Repo for our paper *"Predicting Transitional Care Breakdown from Discharge Requests Using Large Language Models"* where we look at the relationship between discharge summaries and how GPs complete any requests.

## Quickstart

```bash
pip install -r requirements.txt
axolotl train...
evaluate.py
```

## Data

As we are unable to release the Salford discharge summary dataset publically, we create a synthetic dataset of 100 samples using the following prompt for Claude Opus 4.7:

```
PROMPT
```

Run `create_synthetic_dataset.py` to create more discharge summaries. This will also extract GP requests, filter for U&E tests and generate synthetic lab test records.

The resulting sample datasets `sample_dataset.json` can be used for training models.

## Model

As detailed in the paper, we train Llama 3.2 to predict the concordance. Run `format_for_llm.py` to turn the dataset into the llama format then run this axolotl command to train a new model:

`axolotl train...`

The resulting model file `outputs/TODO` can be used for evaluation `evaluate.py`

## Citation

Please cite our paper

```
TODO
```
