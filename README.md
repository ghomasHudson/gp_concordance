# Predicting Transitional Care Breakdown from Discharge Requests Using Large Language Models
> Predicting GP U+E test concordance from discharge summaries

Repo for our paper *"Predicting Transitional Care Breakdown from Discharge Requests Using Large Language Models"* where we look at the relationship between discharge summaries and how GPs complete any requests.

## Quickstart

```bash
pip install -r requirements.txt
axolotl train concordance_prediction_config.yml
```

## Data

As we are unable to release the Salford discharge summary dataset publically, we create a synthetic dataset of 100 samples using the following prompt for Claude Opus 4.7:

```
Generate 10 samples of a hospital discharge summary's "Actions for GP" section
which will contain a few sentences (1-5) describing followup actions the GP
must do when the patient is discharges back into the community.

These samples should contain a request to conduct a U&E test
(e.g. renal profile, review U+Es, sodium, potassium, creatinine,
eGFR, Na, K) and may contain a requested timeframe and rationale).
```

Run `create_synthetic_dataset.py` to create more discharge summaries. This will also extract GP requests, filter for U&E tests and generate synthetic lab test records.

The resulting sample datasets `discharge_summaries.csv` and `lab_tests.csv` can be used for training the concordance prediction model (example files for 100 discharges have been provided).

## Model

As detailed in the paper, we train Llama 3.2 to predict the concordance. Run `format_for_llm.py` to link the summaries and lab results together and convert the dataset files into the llama chat format. Then run this [axolotl](https://www.axolotl.ai) command to train a new model:

`axolotl train concordance_prediction_config.yml`

The resulting model file `outputs/concordance-model` can be used for classification.

## Citation

Please cite our paper

```
TODO
```
