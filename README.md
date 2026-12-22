# Car Insurance: Predicting Annual Claim Cost

Final assignment in Machine Learning. The goal is to predict `annual_claim_cost` for each driver, using only information that is known on the day the policy is signed.

## Files

| File | Content |
|---|---|
| `notebook.ipynb` | All the code: data exploration, `prepare_data`, training, evaluation, error analysis and fairness, with explanations in Markdown |
| `model.pkl` | The trained Elastic Net model (a full Pipeline), saved with joblib |
| `requirements.txt` | The libraries and versions I used |
| `report.pdf` | The report (submitted separately) |

## How to run

1. Python 3.11 or higher. I ran it in Google Colab (Python 3.13).
2. Install the requirements:
   ```
   pip install -r requirements.txt
   ```
3. Put `dataset.csv` (or `dataset_class.csv`) in the same folder as the notebook.
4. Run all the cells (Run all). `random_state=42` is used everywhere, so the results are reproducible. The notebook also saves a new `model.pkl`.

## Using the saved model on new data

Run the imports cell and the two code cells at the start of section 3.1 (the column lists and `prepare_data`), then:

```python
import pandas as pd
import joblib

model = joblib.load('model.pkl')
df_test = pd.read_csv('test.csv')      # same structure as dataset.csv, without annual_claim_cost
X = prepare_data(df_test)
y_pred = model.predict(X)
```

## The model

- **`prepare_data(df)`**: fixed row-by-row rules only (cleaning impossible values, unifying text, building 6 new features). It learns nothing from the data, works on a single row, and returns 28 columns. Leakage columns are removed (`at_fault`, `days_to_settlement`, `police_report_filed`, `claim_count`, `current_premium`).
- **Pipeline**: median imputation and StandardScaler for numeric columns, most-frequent imputation and One-Hot encoding (`handle_unknown='ignore'`) for text columns, then Elastic Net.
- **Hyperparameters**: chosen with GridSearchCV (10-fold CV on 80% of the data): `alpha=0.01`, `l1_ratio=0.5`.
- **Results**: RMSE 6,639 in CV and 6,978 on the test set (20%, checked once), compared with 7,457 and 7,848 for a constant prediction (the mean).
- **Final model**: after all decisions were made, the model was trained on all 45,000 drivers and saved as `model.pkl`.
- Random Forest (`min_samples_leaf=20`) was better (CV RMSE 6,438), but the assignment requires an Elastic Net in `model.pkl`, so Random Forest is used only for comparison and error analysis.
