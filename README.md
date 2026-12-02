# Heart Disease Classification App

**BDA700 — Health Analytics | Project Milestone 2**

## Project Overview

The goal of this project is to develop an interactive machine learning application that predicts the presence or absence of heart disease based on patient characteristics and clinical measurements. We use a Random Forest classification model and Streamlit to allow users to enter patient information and receive predictions through a user-friendly interface.

## Dataset

For this project, we used the Cleveland Heart Disease dataset from the UCI Machine Learning Repository. The dataset contains 303 patient records, 13 input features and one target variable.

The features include patient characteristics such as age and sex, as well as clinical measurements such as blood pressure, cholesterol and maximum heart rate.

The original target variable was converted into a binary classification problem:

- **0:** Absence of heart disease
- **1:** Presence of heart disease (original values 1–4)

**Dataset source:** [UCI Heart Disease Dataset](https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data)

## Exploratory Data Analysis

Before training the model, we explored the dataset to better understand its characteristics, identify missing values and examine relationships between patient features and heart disease status.

### Dataset Overview

| Characteristic | Result |
|---|---:|
| Total records | 303 |
| Input features | 13 |
| Target variables | 1 |
| Duplicate records | 0 |
| Missing values | 6 |
| Average age | 54.44 years |
| Minimum age | 29 years |
| Maximum age | 77 years |

### Class Distribution

![Class Distribution](visualizations/class_distribution.png)

The dataset contains 164 patients without heart disease (54.13%) and 139 patients with heart disease (45.87%). We can see that the two classes are relatively balanced, with slightly more patients in the absence class. A stratified train-test split was used to maintain similar class proportions during training and evaluation.

### Missing Values

![Missing Values](visualizations/missing_values.png)

We identified six missing values in the dataset, with four in the `ca` column and two in the `thal` column. Instead of removing these records, we handled the missing values through imputation so that all 303 patient records could be retained.

### Age Distribution

![Age Distribution](visualizations/age_distribution.png)

Patients with heart disease tend to be concentrated between their mid-50s and mid-60s, while patients without heart disease are more commonly represented at younger ages. However, there is still considerable overlap between the two groups, suggesting that age alone is not enough to determine heart disease status.

### Cholesterol Distribution

![Cholesterol Distribution](visualizations/cholesterol_distribution.png)

Patients with heart disease have a slightly higher median cholesterol level compared to patients without heart disease. However, both groups have similar distributions and contain outliers. This suggests that cholesterol alone may not be sufficient to distinguish between the two groups.

### Maximum Heart Rate

![Maximum Heart Rate](visualizations/heart_rate_distribution.png)

Patients without heart disease generally achieved a higher maximum heart rate than patients with heart disease. We can see a noticeable difference between the median values of the two groups, suggesting that maximum heart rate may be a useful feature for classification.

### Correlation Analysis

![Correlation Heatmap](visualizations/correlation_heatmap.png)

Among the numerical features, the number of major vessels (`ca`) has the strongest positive correlation with heart disease status at 0.46, followed by ST depression (`oldpeak`) at 0.42. Maximum heart rate (`thalach`) has a negative correlation of -0.42, indicating that lower maximum heart rates are associated with the presence of heart disease in this dataset. These relationships represent associations rather than causation.

## Data Preprocessing

Before training the model, we prepared the dataset using the following steps:

- Identified missing values in the `ca` and `thal` columns.
- Used median imputation for missing numerical values.
- Used most frequent value imputation for missing categorical values.
- Standardized numerical features using `StandardScaler`.
- Encoded categorical features using `OneHotEncoder`.
- Converted the target variable into binary classes.

The dataset was divided into an 80/20 stratified training and testing split, resulting in 242 training records and 61 testing records.

All fitted preprocessing steps were included in a machine learning pipeline and fitted using only the training data to prevent data leakage.

## Model Training

We selected a Random Forest classifier because it can capture complex relationships between patient characteristics and the presence of heart disease.

The model was trained using the following parameters:

| Parameter | Value |
|---|---|
| Model | RandomForestClassifier |
| Number of trees | 100 |
| Maximum depth | 6 |
| Random state | 42 |
| Training size | 80% |
| Testing size | 20% |

After training, the complete pipeline was saved as `classification_model.joblib` using Joblib. This allows the Streamlit application to load the trained model and generate predictions without retraining it each time.

We also reloaded the saved model and verified that it produced the same class predictions as the original trained model.

## Cross-Validation

To evaluate the consistency of the model, we performed five-fold cross-validation using only the training dataset.

| Fold | Accuracy |
|---|---:|
| Fold 1 | 89.8% |
| Fold 2 | 79.6% |
| Fold 3 | 83.3% |
| Fold 4 | 72.9% |
| Fold 5 | 77.1% |
| Mean accuracy | 80.5% |
| Standard deviation | 5.7 percentage points |

![Cross-Validation](visualizations/cross_validation.png)

The model achieved an average cross-validation accuracy of 80.5%. We can see that performance varies across the five folds, with accuracy ranging from 72.9% to 89.8%. The average cross-validation accuracy is lower than the final testing accuracy, suggesting that the model's performance depends partly on how the data is divided. This highlights the importance of evaluating the model across multiple data splits rather than relying on a single accuracy score.

## Model Evaluation

We evaluated the trained model using the held-out testing dataset and obtained the following results:

| Metric | Score |
|---|---:|
| Accuracy | 90.2% |
| Precision (Presence) | 84.4% |
| Recall (Presence) | 96.4% |
| F1-score (Presence) | 90.0% |
| ROC-AUC | 93.9% |

![Model Performance](visualizations/model_performance.png)

### Confusion Matrix

![Confusion Matrix](visualizations/confusion_matrix.png)

| Actual / Predicted | Absence | Presence |
|---|---:|---:|
| Absence | 28 | 5 |
| Presence | 1 | 27 |

Our model achieved an accuracy of 90.2%, correctly classifying 55 out of 61 patients in the testing dataset. The model also achieved a recall of 96.4%, meaning that it correctly identified 27 out of 28 patients who had heart disease. Although the model produced five false positives, it only produced one false negative. Overall, the results suggest that the model performs well on the testing dataset, but further testing would be needed to determine how well it generalizes to other patient populations.

### ROC Curve

![ROC Curve](visualizations/roc_curve.png)

The model achieved a ROC-AUC score of 0.939, indicating that it was able to distinguish well between patients with and without heart disease in the testing dataset. The ROC curve remains well above the diagonal reference line, showing that the model performs better than random classification.

## Feature Importance

![Feature Importance](visualizations/feature_importance.png)

The Random Forest model provides feature importance scores that help us understand which transformed features contribute most to its predictions.

| Transformed Feature | Importance |
|---|---:|
| Maximum heart rate (`thalach`) | 0.1090 |
| Reversible defect (`thal_7.0`) | 0.1023 |
| Number of major vessels (`ca`) | 0.0982 |
| Normal thallium result (`thal_3.0`) | 0.0949 |
| Asymptomatic chest pain category (`cp_4.0`) | 0.0855 |
| ST depression (`oldpeak`) | 0.0721 |
| Age (`age`) | 0.0658 |
| Cholesterol (`chol`) | 0.0623 |
| Resting blood pressure (`trestbps`) | 0.0499 |
| Upsloping ST segment (`slope_1.0`) | 0.0385 |

Maximum heart rate was the most important individual transformed feature, followed by the reversible defect category and the number of major vessels. These findings are consistent with some of the patterns observed during exploratory data analysis. Since categorical variables were one-hot encoded, their individual categories appear separately in the feature importance results. These scores help explain the model's behaviour but do not establish causal relationships or indicate whether a feature increases or decreases a prediction.

## Reproducing Model Training

The model was trained and tested using Python 3.11.

To install the required dependencies and reproduce the model training, run the following commands from the project directory:

```bash
python -m pip install -r requirements.txt
python train_model.py
```

Running the training script will:

- Load and prepare the dataset.
- Perform exploratory data analysis.
- Train and evaluate the Random Forest model.
- Perform five-fold cross-validation.
- Generate feature importance scores.
- Save the trained pipeline as `classification_model.joblib`.
- Generate charts in the `visualizations` folder.

## Application Features

text here

## Running the Application Locally

text here

## How to Use the Application

text here

## Live Streamlit Application

text here

## Limitations

This project uses a relatively small dataset of 303 patient records from a single cohort, which may limit the model's ability to generalize to other patient populations. Although the model achieved a testing accuracy of 90.2%, the lower cross-validation accuracy shows that its performance varies across different data splits.

The application was developed for educational purposes only. Its predictions should not be used as a substitute for professional medical diagnosis or clinical decision-making.

## References

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1988). *Heart Disease* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X (CC BY 4.0).
