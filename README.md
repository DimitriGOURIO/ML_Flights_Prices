# Flight Ticket Price Prediction

Predicting the price of US economy flight tickets from the information available at search time (route, airline, dates, stops, fare type).

**Final result: an average error of $62 on unseen, later data, against $88 for a Ridge regression (−29%).**

Machine learning group project, ESILV, 2026. Team: Nathan Belaisch, Dimitri Gourio, Raphaël Herz.

![Predicted and actual fares on the test set](results/final_predictions_vs_actual.png)

## Approach

1. **Data:** random sample of 350,000 Expedia offers from 2022, of which 349,169 remain after cleaning.
2. **Features:** 18 variables, including route, airline, number of stops, flight duration and days before departure.
3. **Validation:** chronological split (train, then validation, then test), so the model is always evaluated on later searches than those it learned from.
4. **Models:** Ridge, Decision Tree, Random Forest, CatBoost and a 50/50 average of the last two.
5. **Final test:** the model is chosen on the validation set, then evaluated on 53,165 held-out offers.

## Results on the test set

| Model | MAE (USD) | R² |
|---|---:|---:|
| Ridge (baseline) | 87.90 | 0.555 |
| Random Forest | 66.63 | 0.696 |
| CatBoost | 61.86 | 0.741 |
| **Random Forest + CatBoost (selected)** | **62.06** | **0.734** |

All models are trained on the same 120,000 offers. CatBoost alone is slightly better on the test, but the ensemble was selected beforehand on the validation set, so we kept it: choosing a model from its test score would bias the evaluation.

The Ridge test score was computed after the project with the same data and preprocessing. Run `notebooks/ridge_test_baseline.py` to reproduce it; the notebooks report its validation MAE ($92.36).

## Preventing data leakage

- The split follows the search date instead of being random.
- Missing distances are imputed with statistics learned from the training rows only.
- Scaling, encoding and imputation are fitted inside scikit-learn pipelines.

## Limitations

- Expensive tickets are harder to predict: the average error reaches $198 above $600.
- The share of Basic Economy fares rises from 8.8% in training to 26.8% in the test period.
- The data are from 2022 and cover US routes only, so the model does not predict current prices.
- The hyperparameter search was small.

## Repository

| Folder | Content |
|---|---|
| `notebooks/` | Extraction, preprocessing and baselines, model development, final evaluation |
| `results/` | Tables and figures |
| `data/` | Cleaned dataset (zipped) |
| `report/`, `slides/` | Final report and presentation |

## Run the project

```bash
pip install -r requirements.txt
```

1. Unzip `data/flight_prices_clean.zip` into `data/`.
2. Run `03_Model_Development.ipynb`, then `04_Final_Evaluation.ipynb` from the `notebooks/` folder.

Notebook 02 also needs the raw sample (132 MB), which is too large for GitHub. To rebuild it, run notebook 01 on Kaggle with the [original dataset](https://www.kaggle.com/datasets/dilwong/flightprices) and place `flight_prices_raw_350k.csv` in `data/`.

## Use of AI tools

ChatGPT, Claude and Gemini were used for code support, debugging and documentation. The team reviewed and corrected the results.
