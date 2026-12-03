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

The Heart Disease Classification App was developed using Streamlit to provide an interactive and user-friendly interface for the trained Random Forest model. The application allows users to enter patient characteristics and clinical measurements and receive real-time classification results without requiring programming or machine learning knowledge.

![Application Interface](screenshots/app_interface.png)

The main features of the application include:

- **Interactive input form:** All 13 features from the Cleveland Heart Disease dataset are organized into three sections: Patient Profile, Cardiac Measurements, and Stress Test & Imaging.
- **Input validation:** Numerical inputs are restricted to the observed ranges in the original dataset, while categorical inputs are presented through dropdown menus to ensure valid feature values.
- **Missing-value handling:** Users can select an unknown value for the number of major vessels and the thallium test result. These values are automatically handled through the preprocessing pipeline.
- **Real-time predictions:** The application loads the saved Random Forest pipeline and generates predictions without retraining the model.
- **Probability visualization:** The predicted class is displayed alongside the probabilities of both the presence and absence of heart disease, supported by horizontal probability bars.
- **Model performance dashboard:** The sidebar displays the dataset characteristics, model information, evaluation metrics, and cross-validation accuracy.
- **Input transparency:** Users can expand the submitted feature values section to view the numerical representation of their inputs used by the model.
- **Responsible use:** The application provides an educational disclaimer and communicates the limitations of the model and its predicted probabilities.

### Input Features

| Feature | Description | Accepted Values |
|---|---|---|
| `age` | Patient age in years | 29–77 |
| `sex` | Sex category recorded in the dataset | Female (0), Male (1) |
| `cp` | Chest pain type | Typical angina (1), Atypical angina (2), Non-anginal pain (3), Asymptomatic (4) |
| `trestbps` | Resting blood pressure (mmHg) | 94–200 |
| `chol` | Serum cholesterol (mg/dL) | 126–564 |
| `fbs` | Fasting blood sugar greater than 120 mg/dL | No (0), Yes (1) |
| `restecg` | Resting electrocardiographic result | Normal (0), ST-T wave abnormality (1), Left ventricular hypertrophy (2) |
| `thalach` | Maximum heart rate achieved (bpm) | 71–202 |
| `exang` | Exercise-induced angina | No (0), Yes (1) |
| `oldpeak` | ST depression induced by exercise relative to rest | 0.0–6.2 |
| `slope` | Slope of the peak exercise ST segment | Upsloping (1), Flat (2), Downsloping (3) |
| `ca` | Number of major vessels colored by fluoroscopy | 0–3, Unknown |
| `thal` | Thallium test result | Normal (3), Fixed defect (6), Reversible defect (7), Unknown |

The numerical ranges are based on the observed values in the Cleveland dataset rather than clinical reference ranges. Categorical inputs retain the original dataset encodings to ensure compatibility with the trained model.

### Application Architecture

The application integrates the user interface with the previously trained machine learning pipeline. User inputs are converted into a Pandas DataFrame with the same feature names and structure used during model training.

The saved pipeline automatically applies the required preprocessing steps before passing the transformed data to the Random Forest classifier. This ensures consistency between model training and inference.

```mermaid
flowchart TD
    A["Streamlit User Interface"] --> B["13 Patient Input Features"]
    B --> C["Pandas DataFrame"]
    C --> D["Saved Preprocessing Pipeline"]
    D --> E["Random Forest Classifier"]
    E --> F["Predicted Class"]
    E --> G["Class Probabilities"]
    F --> H["Streamlit Classification Results"]
    G --> H
```

The application uses `model.predict()` to generate the predicted class and `model.predict_proba()` to obtain the corresponding class probabilities. The complete pipeline is loaded from `classification_model.joblib` using Joblib and cached using Streamlit's `st.cache_resource` to avoid repeatedly loading the model.

## Running the Application Locally

### Prerequisites

- Python 3.11
- Git
- A web browser
- Access to the project repository

### Installation

**1. Clone the GitHub repository:**

```bash
git clone https://github.com/aahmed323/BDA700-PM02-G3.git
cd BDA700-PM02-G3
```

**2. Create a virtual environment:**

```bash
python -m venv .venv
```

Activate the virtual environment.

On Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

**3. Install the required dependencies:**

```bash
python -m pip install -r requirements.txt
```

**4. Launch the Streamlit application:**

```bash
python -m streamlit run classification_app.py
```

**5. Open the application in a web browser:**

http://localhost:8501

The trained model is already included in the repository. Therefore, running `train_model.py` is not required unless the user wants to reproduce the model training and evaluation process.

### Repository Structure

```text
BDA700-PM02-G3/
│
├── classification_app.py
├── classification_model.joblib
├── train_model.py
├── processed.cleveland.data
├── requirements.txt
├── README.md
│
├── visualizations/
│   ├── age_distribution.png
│   ├── cholesterol_distribution.png
│   ├── class_distribution.png
│   ├── confusion_matrix.png
│   ├── correlation_heatmap.png
│   ├── cross_validation.png
│   ├── feature_importance.png
│   ├── heart_rate_distribution.png
│   ├── missing_values.png
│   ├── model_performance.png
│   └── roc_curve.png
│
└── screenshots/
    ├── app_interface.png
    ├── prediction_absence.png
    └── prediction_presence.png
```

| File or Directory | Description |
|---|---|
| `classification_app.py` | Streamlit application and prediction functionality |
| `classification_model.joblib` | Serialized preprocessing and classification pipeline |
| `train_model.py` | Dataset preparation, exploratory analysis, model training and evaluation |
| `processed.cleveland.data` | Original Cleveland Heart Disease dataset |
| `requirements.txt` | Required Python libraries and package versions |
| `README.md` | Project documentation and application instructions |
| `visualizations/` | Exploratory data analysis and model evaluation charts |
| `screenshots/` | Application interface and prediction examples |

## How to Use the Application

The application is designed to provide a straightforward classification process through an interactive form.

1. Open the application locally or through the deployed Streamlit URL.
2. Review the application description, instructions, and educational disclaimer.
3. Enter the patient characteristics in the **Patient Profile** section.
4. Enter the clinical measurements in the **Cardiac Measurements** section.
5. Complete the **Stress Test & Imaging** section. If the number of major vessels or thallium test result is unavailable, select **Unknown / not available**.
6. Click the **Predict** button to generate a classification.
7. Review the predicted class and the probabilities associated with both possible outcomes.
8. Optionally, expand the submitted feature values section to inspect the numerical inputs passed to the model.

The application includes prefilled example values so that users can immediately explore its functionality without entering personal medical information.

### Example 1: Absence of Heart Disease

![Prediction - Absence of Heart Disease](screenshots/prediction_absence.png)

In the first example, we entered the characteristics of a 43-year-old female patient with non-anginal chest pain, a resting blood pressure of 122 mmHg, a normal resting ECG result, and a normal thallium test result.

The model generated the following classification:

| Output | Result |
|---|---:|
| Predicted class | 0 — Absence of heart disease |
| Probability of absence | 96.9% |
| Probability of presence | 3.1% |

For this combination of input features, the Random Forest classifier assigns a substantially higher probability to the absence class and consequently predicts class 0.

### Example 2: Presence of Heart Disease

![Prediction - Presence of Heart Disease](screenshots/prediction_presence.png)

In the second example, we entered the characteristics of a 60-year-old male patient with atypical angina, a resting blood pressure of 140 mmHg, elevated fasting blood sugar, an ST-T wave abnormality, and a reversible thallium test defect.

The model generated the following classification:

| Output | Result |
|---|---:|
| Predicted class | 1 — Presence of heart disease |
| Probability of absence | 30.0% |
| Probability of presence | 70.0% |

For this combination of input features, the classifier assigns a higher probability to the presence class and consequently predicts class 1.

These examples demonstrate that the application can generate both classification outcomes and dynamically update the displayed probabilities based on the submitted patient characteristics.

The probabilities represent the outputs of the trained Random Forest classifier and should not be interpreted as clinically validated estimates of an individual's actual medical risk.

### Application Testing

We tested the application locally to verify the integration between the Streamlit interface and the saved machine learning pipeline.

| Test | Expected Behaviour | Status |
|---|---|---|
| Application initialization | Application and trained model load successfully | Passed |
| Input form | All 13 input features are available | Passed |
| Model performance dashboard | Evaluation metrics are displayed in the sidebar | Passed |
| Negative classification | Application generates a class 0 prediction | Passed |
| Positive classification | Application generates a class 1 prediction | Passed |
| Probability display | Both class probabilities are displayed | Passed |
| Repeated predictions | Results update when different inputs are submitted | Passed |

The local testing results demonstrate that the application successfully integrates the trained model with an interactive user interface and supports both possible classification outcomes.

## Live Streamlit Application

The application is designed for deployment through Streamlit Community Cloud, allowing users to access the classification model directly through a web browser without installing Python or the required dependencies.

**Application URL:**

[Heart Disease Classification App](https://bda700-heart-disease-g3.streamlit.app/)

### Deployment Configuration

| Parameter | Configuration |
|---|---|
| Hosting platform | Streamlit Community Cloud |
| GitHub repository | aahmed323/BDA700-PM02-G3 |
| Branch | main |
| Main file | classification_app.py |
| Python version | 3.11 |
| Dependencies | requirements.txt |
| Saved model | classification_model.joblib |
| Intended accessibility | Public |

Streamlit Community Cloud uses the GitHub repository as the source of the application code and dependencies. Changes pushed to the repository can be reflected in the deployed application without requiring manual distribution of updated application files.

## Limitations

This project uses a relatively small dataset of 303 patient records from a single cohort, which may limit the model's ability to generalize to other patient populations. Although the model achieved a testing accuracy of 90.2%, the lower cross-validation accuracy shows that its performance varies across different data splits.

The application was developed for educational purposes only. Its predictions should not be used as a substitute for professional medical diagnosis or clinical decision-making.

The input ranges and categorical options available in the application are based on the original Cleveland dataset. While these restrictions help maintain consistency with the training data, they may limit the applicability of the model to patients whose characteristics fall outside the observed dataset ranges.

Additionally, the predicted class probabilities have not been externally calibrated or clinically validated. Future improvements could include evaluation on larger and more diverse patient populations, probability calibration, comparison with alternative classification algorithms, and further investigation of model fairness across demographic groups.

## References

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1988). *Heart Disease* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X (CC BY 4.0).
