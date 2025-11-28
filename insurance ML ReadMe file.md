# Insurance Charges Prediction -- ML Regression Project

This project applies several machine learning regression models to
predict medical insurance charges using the popular **insurance.csv**
dataset. The workflow includes data cleaning, preprocessing, encoding,
scaling, model training, evaluation, and performance comparison.

------------------------------------------------------------------------

## Project Overview

The goal is to build accurate regression models that can estimate a
person's medical insurance cost using key features such as:

-   Age\
-   Sex\
-   BMI\
-   Number of children\
-   Smoking status\
-   Region

The project compares multiple models including:

-   Linear Regression\
-   Random Forest Regressor\
-   Gradient Boosting Regressor\
-   Support Vector Regression (SVR)\
-   Tuned Random Forest\
-   Tuned Gradient Boosting

------------------------------------------------------------------------

## Key Steps in the Code

### 1. **Load the Dataset**

``` python
df = pd.read_csv("Downloads/insurance.csv")
```

### 2. **Data Exploration**

-   View `.tail()`, `.describe()`
-   Check null values
-   Plot correlation heatmap

### 3. **Handling Missing Values**

Missing numeric and categorical values are filled using: - Mean
(numeric) - Mode (categorical)

### 4. **Label Encoding**

Categorical columns (`sex`, `smoker`, `region`) are converted to numeric
labels.

### 5. **Feature Scaling**

All numeric data is scaled using:

``` python
StandardScaler()
```

### 6. **Train-Test Split**

80% training and 20% testing:

``` python
train_test_split(X_scaled, Y, test_size=0.2)
```

### 7. **Model Training & Comparison**

Models included: - Linear Regression\
- Random Forest\
- Gradient Boosting

Each model prints its **R² score**, and the best-performing model is
identified automatically.

### 8. **Custom Tuned Models**

Two tuned models are additionally trained: - Random Forest (900 trees,
tuned hyperparameters) - Gradient Boosting (100 trees, custom depth /
learning rate)

### 9. **Dummy Encoding + SVR**

A second pipeline uses one-hot encoded data to train: - SVR - Random
Forest Regressor

------------------------------------------------------------------------

## Evaluation Metric

All models are evaluated using:

``` python
r2_score()
```

R² score indicates how well the model explains the variation in
insurance charges.

------------------------------------------------------------------------

## Technologies Used

-   Python\
-   Pandas\
-   NumPy\
-   Scikit-Learn\
-   Seaborn\
-   Matplotlib

------------------------------------------------------------------------

## How to Run

1.  Place `insurance.csv` in the location:

        Downloads/insurance.csv

2.  Install required libraries:

    ``` bash
    pip install pandas numpy scikit-learn seaborn matplotlib xgboost
    ```

3.  Run the Python script:

    ``` bash
    python insurance_regression.py
    ```

------------------------------------------------------------------------

## Output

The script produces:

-   Summary statistics\
-   Heatmap visualization\
-   R² scores for every model\
-   Best model summary\
-   Final accuracy for tuned models\
-   SVR and RF accuracy using dummy encoding

------------------------------------------------------------------------

## License

Free to use and modify for educational and project purposes.
