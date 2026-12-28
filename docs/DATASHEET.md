# Datasheet — Medical Cost Personal Dataset (Machine Learning with R)

Following Gebru et al. (2021), *Datasheets for Datasets*. Facts are from the public source; this repository did not collect any data.

## Motivation
- **Purpose:** public benchmark for health-insurance pricing.
- **Source:** [https://github.com/stedy/Machine-Learning-with-R-datasets](https://github.com/stedy/Machine-Learning-with-R-datasets).

## Composition
- **Instances:** 1,338 rows; each row is one record.
- **Target:** `charges`.
- **Population:** simulated U.S. beneficiaries (based on U.S. Census demographics).
- **Missing data:** 0.0% of feature cells overall.

| Column | Description | Type | Missing |
|---|---|---|---|
| `age` | Age | numeric | 0.0% |
| `sex` | Sex | categorical | 0.0% |
| `bmi` | Body Mass Index (BMI) | numeric | 0.0% |
| `children` | Number of Children | numeric | 0.0% |
| `smoker` | Smoker | categorical | 0.0% |
| `region` | Region (U.S.) | categorical | 0.0% |

## Collection process
See the original source and citation. Collection protocol, consent and sampling are as documented by the dataset authors.

## Preprocessing in this repository
- rows with missing target and exact duplicate records dropped (so duplicates cannot straddle train/test or CV folds).
- Imputation, scaling and encoding happen inside the model pipeline (see `src/features.py`); the raw CSV in `dataset/` is unchanged.

## Uses and known limitations
- The dataset is simulated from U.S. census demographics and does not reflect any real insurer's book of business.
- Charges are heavy-tailed; errors are much larger for smokers and high-BMI individuals.
- Sex and region are used as rating factors here; regulators restrict such factors in many markets.

## Distribution and maintenance
Redistributed here for reproducibility under the source's terms. Please cite the original authors:

```bibtex
@book{lantz2013machine,
  author = {Lantz, Brett},
  title = {Machine Learning with R},
  publisher = {Packt Publishing},
  year = {2013},
  isbn = {978-1782162148}
}
```
