# Auto Price Prediction (PRCP-1017)

Predicting the price of imported cars from their specifications, and explaining which features drive price.

## Problem

A car business wants to know how price changes with a car's specifications, so it can adjust designs and strategy to reach target price levels and understand pricing in a new market.

This project has two goals:

1. **Predict** a car's price from 25 specifications (a regression problem).
2. **Explain** which features drive price, and by how much.

## Dataset

- 1985 imported cars: **201 cars, 26 columns** (10 text columns and 16 numeric columns).
- The dataset description lists 205 cars. The supplied file already had the 4 cars without a price removed.
- Missing values are marked `?` in the file. `normalized_losses` is missing for 18.4% of cars, and five other columns are missing under 2%.
- The data file has no header row, so column names come from the dataset description.

## Approach

| Step | What was done | Why |
|---|---|---|
| Load and check | Read `?` as missing, checked duplicates and the target | A missing price cannot be predicted or filled in |
| EDA | Target, numeric and categorical distributions, correlations, price by category, price by make | Understand the data before modelling |
| Unusual values | Compression ratios above 15 were checked against fuel type | All 20 are diesel cars, so they are genuine and were kept |
| Prepare | Words converted to numbers, `symboling` treated as a category, 80/20 split stratified by price band | `symboling` has a U-shaped link with price |
| Pipeline | Median/most-frequent filling, scaling, one-hot encoding inside one pipeline | No information leaks from validation or test data |
| Compare models | 10 models with repeated 5-fold cross-validation (3 repeats) | A single split on 201 cars is unreliable |
| Final test | Best models scored once on 41 held-out cars | An honest estimate of accuracy |
| Explain | Permutation importance and Lasso coefficients | Management asked how price varies with each feature |
| Save | Final model refitted on all cars and saved with joblib | Reuse without retraining |

## Results

Cross-validated on the 160 training cars (average of 15 scores):

| Model | RMSE | MAE | R2 |
|---|---|---|---|
| Gradient Boosting (log price) | 2,192 +/- 381 | 1,469 | 0.907 |
| Random Forest | 2,216 +/- 392 | 1,506 | 0.904 |
| Lasso tuned (log price) | 2,396 +/- 985 | 1,452 | 0.894 |
| Ridge (log price) | 2,517 +/- 941 | 1,549 | 0.887 |
| Baseline (always the mean price) | 7,969 +/- 1,322 | 5,911 | -0.03 |

Held-out test set (41 cars, scored once):

| Model | RMSE | MAE | R2 | MAE as % of mean price |
|---|---|---|---|---|
| Gradient Boosting (log price) | 1,883 | 1,442 | 0.94 | 11.2% |
| Random Forest | 1,956 | 1,481 | 0.93 | 11.5% |
| Lasso tuned (log price) | 1,977 | 1,492 | 0.93 | 11.6% |

The top models are close to each other, so differences between them are within noise for a sample this small.

## Key findings

- **Engine size and curb weight** matter most to the best model (permutation importance about 2,790 and 2,781), followed by highway mileage.
- **Brand premiums** (Lasso effects, other features held fixed): bmw +46.5%, porsche +45.6%, audi +24.6%, mercedes-benz +22.6%. Cheaper brands are negative (peugot -9.3%, mitsubishi -8.9%, toyota -7.3%).
- **Convertibles** cost about 23% more, and each one-standard-deviation increase in curb weight is linked with about 18% higher price.
- These are associations in this dataset, not proven causes.

## Challenges

- Very small dataset, handled with repeated cross-validation.
- Missing values, filled inside the pipeline.
- Right-skewed price (skewness 1.81), reduced to 0.68 with a log transform.
- Overlapping features (city and highway mileage correlate 0.97).
- Rare categories, handled by an encoder that ignores unseen categories.
- Ordinary linear regression diverged (about 100 encoded columns against about 128 training cars per fold), so Ridge and Lasso were used instead.
- Tuning improved Lasso but not Ridge.

## Recommendation

Use **Gradient Boosting on log price** to predict prices, and the **tuned Lasso model** (almost as accurate) to explain pricing.

## Limitations

- Only 201 cars from 1985, so the model describes that market and must be re-validated or retrained for a new one.
- The test set has 41 cars and none above about 34,000, so accuracy for the most expensive cars is not confirmed.
- Some brands and categories have very few cars, so their effects are uncertain.
- Overlapping features make the effect of a single feature hard to isolate.

## Tools

Python 3, Jupyter Notebook, pandas, numpy, matplotlib, seaborn, scikit-learn (Pipeline, ColumnTransformer, SimpleImputer, StandardScaler, OneHotEncoder, RepeatedKFold, GridSearchCV, Ridge, Lasso, RandomForestRegressor, GradientBoostingRegressor, permutation_importance) and joblib.

## How to run

1. Install the libraries:
   ```
   pip install pandas numpy matplotlib seaborn scikit-learn joblib jupyter
   ```
2. Put the dataset file from the project zip in the same folder as the notebook, and set `DATA_PATH` in the loading cell to its file name.
3. Open the notebook with `jupyter notebook`.
4. Choose **Kernel > Restart Kernel and Run All Cells**.

## Files

| File | Description |
|---|---|
| `Auto_Price_Prediction.ipynb` | Full analysis, models, reports and conclusion |
| `car_price_model.joblib` | Saved Gradient Boosting model (log price) with its feature lists |
| `README.md` | This file |

## Using the saved model

```python
import joblib
saved = joblib.load('car_price_model.joblib')
model = saved['model']
# X_new must contain these columns: saved['num_features'] + saved['cat_features']
# prices = model.predict(X_new)
```
