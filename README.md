# Flight Ticket Price Prediction — ESILV ML 2026

**Team:** Nathan Belaisch, Dimitri Gourio, Raphaël Herz  
**Submission:** Week 4 — Final Evaluation

## 1. Project objective

The goal of this project is to predict the total fare of US economy flight tickets in USD using information available at search time. This is a supervised regression problem, with `totalFare` as the target variable.

The data come from the [Flight Prices dataset on Kaggle](https://www.kaggle.com/datasets/dilwong/flightprices/data), which contains historical flight offers from 2022. We use a random sample of 350,000 observations to reduce memory usage and computation time. After cleaning, 349,169 observations remain, with 18 input features used for modeling.

## 2. Project structure

```text
Group_XX_DS_Project/
├── data/
│   ├── flight_prices_raw_350k.csv
│   └── flight_prices_clean.csv
├── notebooks/
│   ├── 01_Data_Extraction.ipynb
│   ├── 02_Preprocessing_and_Baseline.ipynb
│   ├── 03_Model_Development.ipynb
│   └── 04_Final_Evaluation.ipynb
├── results/
├── report/
│   └── Report_Group_XX.pdf
├── slides/
│   ├── FlightPrices_Final_Presentation.pptx
│   └── Oral_Defense_Guide.md
├── ai_governance/
│   ├── AI_AUDIT.md
│   ├── CONTRIBUTIONS.md
│   └── PROMPT_LOG.md
├── requirements.txt
└── README.md
```

- **Notebook 01:** random sampling of the original Kaggle dataset using chunks.
- **Notebook 02:** exploratory data analysis, cleaning, feature engineering, baseline models and Simple AutoML v0.1.
- **Notebook 03:** hyperparameter tuning, Decision Tree, Random Forest, permutation importance, feature selection, CatBoost, ensemble learning and validation error analysis.
- **Notebook 04:** refit of the selected models, final chronological test, error analysis and bootstrap confidence interval.
- **Results:** CSV tables and figures from the experiments.
- **Report:** final scientific report.
- **Slides:** final presentation and oral defense guide.
- **AI governance:** team contributions, selected AI interactions and an audit of identified issues and corrections.

## 3. How to run the project

Extract the archive and open a terminal in the project root (the folder containing `requirements.txt`). A virtual environment is recommended. Install the dependencies and start Jupyter:

```bash
python -m pip install -r requirements.txt
cd notebooks
jupyter notebook
```

Run the notebooks in the following order:

1. `02_Preprocessing_and_Baseline.ipynb`
2. `03_Model_Development.ipynb`
3. `04_Final_Evaluation.ipynb`

Both CSV datasets are included in the submission. Notebook 01 is optional for local execution: it shows a preview of the provided sample when the original Kaggle dataset is unavailable. Repeating the original extraction requires the full `itineraries.csv` dataset in the Kaggle environment.

Run the cells in order. Notebook 02 regenerates the cleaned dataset, and the notebooks save their result tables in `results/`. Fixed random seeds (mainly 42) are used for sampling and model training. The dependencies are pinned in `requirements.txt`. The earlier notebooks were executed in a different Python environment; small numerical differences may occur when rerunning the experiments.

## 4. Experimental methodology

The dataset is split chronologically using `searchDate` to evaluate predictions on later flight searches.

| Dataset | Search date range | Observations |
|---|---|---:|
| Training | 2022-04-16 to 2022-08-14 | 244,076 |
| Validation | 2022-08-15 to 2022-09-09 | 51,928 |
| Test | 2022-09-10 to 2022-10-05 | 53,165 |

Hyperparameter tuning uses a separate chronological split within the training period, with 20,000 training observations and 5,000 tuning observations. The separation date is July 15, 2022.

Missing flight distances are handled using training-based statistics. For model tuning and development, originally missing distances are restored before fitting the preprocessing pipeline or the CatBoost model. Permutation importance is computed on the internal tuning sample, not the test set.

The main Week 3 models are trained on the same fixed sample of 60,000 training observations and evaluated on the same validation set. The test set is excluded from training, feature selection and model selection in Notebooks 02–03. In Notebook 04, the selected Random Forest and CatBoost configurations are refitted on a fixed sample of 120,000 observations from the combined training and validation periods (296,004 observations), then evaluated on the reserved 53,165-row test set. The ensemble weights remain 50/50.

## 5. Main results

MAE (Mean Absolute Error) is the main evaluation metric because it measures the average absolute prediction error in USD. RMSE and R² are also reported.

| Model (Week 3) | Validation MAE (USD) | Validation RMSE (USD) | Validation R² |
|---|---:|---:|---:|
| Decision Tree | 74.80 | 118.28 | 0.547 |
| Random Forest | 68.49 | 106.33 | 0.634 |
| CatBoost | 64.41 | **98.52** | **0.686** |
| Ensemble (50% Random Forest, 50% CatBoost) | **64.05** | 99.61 | 0.679 |

The ensemble achieves the lowest validation MAE, while CatBoost achieves the best RMSE and R². The Week 2 Simple AutoML v0.1 model achieved a validation MAE of 69.93 USD, but it was trained on the full training set (244,076 observations), so it is only a reference and not a controlled comparison with the Week 3 models.

Reducing the number of features from 18 to 10 increased the Random Forest validation MAE from 68.49 to 83.58 USD. We therefore kept all 18 features.

Detailed results are available in `results/week3_final_model_comparison.csv` and the other CSV files in `results/`.

### Final test results (Week 4)

| Model (120k training) | Test MAE (USD) | Test RMSE (USD) | Test R² |
|---|---:|---:|---:|
| Random Forest | 66.63 | 101.12 | 0.696 |
| CatBoost | **61.86** | **93.39** | **0.741** |
| Ensemble (50/50, selected on validation) | 62.06 | 94.63 | 0.734 |

The ensemble remains the primary model because it was selected on validation before the final test. CatBoost performs slightly better on the test, but switching models based on these results would compromise the holdout protocol. Week 3 and Week 4 scores use different training sizes and evaluation periods, so they are not a controlled comparison.

The ensemble's approximate 95% row-bootstrap confidence interval for MAE is $61.42–$62.64 (300 resamples, seed 42). This interval does not account for dependence between offers and is not an interval for individual predictions.

| Actual fare (USD) | Test observations | Ensemble MAE (USD) |
|---|---:|---:|
| 0–150 | 10,140 | 46.63 |
| 150–300 | 19,769 | 44.27 |
| 300–600 | 20,353 | 67.61 |
| Over 600 | 2,903 | 198.08 |

The ensemble MAE is $33.63 for Basic Economy and $72.48 for other economy fares. The Basic Economy share changes from 8.80% in training to 28.57% in validation and 26.83% in test.

Final tables and figures are saved in `results/`, including `week4_test_results.csv`, `week4_error_by_price.csv`, `week4_error_by_fare.csv`, `week4_mae_confidence_interval.csv`, `final_test_comparison.png` and `final_predictions_vs_actual.png`.

## 6. Limitations

- The data are historical, and the representativeness of the sample relative to the full Kaggle dataset has not been verified.
- Training subsets and a limited hyperparameter search are used to reduce computation time. Permutation importance is calculated with one repetition.
- The fare-category distribution changes across periods, and prediction errors are larger for expensive tickets.
- This project is not a real-time flight pricing service. The final test covers a later period of the same historical dataset, not current prices or unseen markets.

## 7. AI governance

ChatGPT, Claude and Gemini are documented as AI tools used during the project. Selected interactions, methodological and technical issues, and team responsibilities are documented in the three Markdown files in `ai_governance/`.
