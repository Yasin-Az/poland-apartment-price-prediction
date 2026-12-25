# Poland Apartment Price Prediction

**Dataset:** [Apartment Prices in Poland (Kaggle)](https://www.kaggle.com/datasets/krzysztofjamroz/apartment-prices-in-poland)

In this project, I tried to predict apartment prices in Poland (in Polish Zloty, PLN) based on apartment features and geographical location. My goal was to build a clean pipeline without data leakage, compare different models fairly, and understand which features actually affect apartment prices, without adding unnecessary complexity.

## Dataset

- The data comes from 11 monthly files (August 2023 to June 2024) downloaded from Kaggle.
- Since many apartment listings stay on the website for several months, I sorted the data by month and kept only the latest listing for each apartment (`id`) using `keep="last"`. This way, we have the latest price for each apartment, and the same apartment cannot appear in both the train and test sets.

## Approach

- **Splitting the data before anything else:** I split the data into 80% train and 20% test sets and used `stratify` on the `city` column to keep the city proportions almost the same in both sets. I also created the initial plots using only `train_df`.
- **Preprocessing inside a Pipeline:** To prevent data leakage, I put all preprocessing steps inside a `ColumnTransformer` and `Pipeline`. For numerical columns, I used median imputation and scaling. For categorical columns, I filled missing values with `"Unknown"` and then applied one-hot encoding.
- **Evaluation Metric:** I compared the models using 5-Fold Cross-Validation and **MAE** because it is easy to understand in PLN and, unlike RMSE, it is not affected too much by a few very expensive apartments.

## Model Comparison and Final Results

Results of 5-Fold Cross-Validation on the training data:

| Model | CV MAE (PLN) | Short Description |
|---|---:|---|
| Ridge | 131,500 | Simple linear model as a baseline |
| LightGBM | 85,288 | Default settings |
| CatBoost | 78,990 | Default settings |
| CatBoost (Tuned) | **75,805** | Using `loss_function="MAE"`, `depth=8`, and 1,200 trees |

After selecting the final model (Tuned CatBoost), I trained it on the full `X_train` and tested it on `X_test`:

- **Test MAE:** 75,641 PLN
- **Test RMSE:** 122,003 PLN
- **Test R²:** 0.91

## Key Takeaways

- **Good Generalization:** The test error (75.6K) was almost the same as the CV error (75.8K). This is a good sign because the model performs almost the same on new data, and there is no clear sign of overfitting.
- **Most Important Price Factors:** Apartment size (`squareMeters`) and location (especially Warsaw, Krakow, longitude, and latitude) had the biggest impact by far, followed by the year of construction and distance from the city center. Even `month_2024_06` was among the top 15 features, which means the month was also useful for predicting apartment prices.
- **Why is RMSE higher than MAE?** This is normal in the housing market because information such as renovation quality, the view, or the apartment's interior condition is not available in our dataset. Because of that, the model makes bigger mistakes on a few special and expensive apartments.

## Tools Used

`Python`, `pandas`, `scikit-learn`, `LightGBM`, `CatBoost`, `matplotlib`, `seaborn`
