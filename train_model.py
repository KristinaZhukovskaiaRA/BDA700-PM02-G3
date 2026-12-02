
# BDA700 - NAA
# Project Milestone 2 - Heart Disease Classification Model Training

# Import libraries

from pathlib import Path
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve
)
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Set project directory and dataset source

BASE = Path(__file__).resolve().parent

SOURCE = 'https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data'

# Input features

FEATURES = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
    'restecg', 'thalach', 'exang', 'oldpeak',
    'slope', 'ca', 'thal'
]

# Separate numerical and categorical features

NUMERIC = [
    'age', 'trestbps', 'chol',
    'thalach', 'oldpeak', 'ca'
]

CATEGORICAL = [
    'sex', 'cp', 'fbs', 'restecg',
    'exang', 'slope', 'thal'
]


# Load and prepare the dataset

def load_data():

    # Load the local dataset or download it from UCI
    local = BASE / 'processed.cleveland.data'

    df = pd.read_csv(
        local if local.exists() else SOURCE,
        header=None,
        names=FEATURES + ['target'],
        na_values='?'
    )

    # Check dataset dimensions and target values
    if df.shape != (303, 14) or df['target'].isna().any():
        raise ValueError(
            'Expected the original 303-row Cleveland dataset.'
        )

    # Convert the target into binary classes
    # 0 = absence, 1 = presence of heart disease
    df['target'] = (df['target'] > 0).astype(int)

    return df


def main():

    df = load_data()

    # Create folder for the visualizations
    plot_dir = BASE / 'visualizations'
    plot_dir.mkdir(exist_ok=True)

    sns.set_theme(style='whitegrid')


    # EDA

    print('\n--- Dataset Overview ---')

    print('Dataset shape:', df.shape)

    print('\nFirst five records:')
    print(df.head())

    print('\nData types:')
    print(df.dtypes)

    print('\nSummary statistics:')
    print(df[NUMERIC].describe().round(2))

    print('\nDuplicate records:', df.duplicated().sum())


    # Missing-value analysis

    print('\n--- Missing Values ---')

    missing = df.isna().sum()

    print(missing)
    print('\nTotal missing values:', missing.sum())

    # Visualize features with missing values
    plt.figure(figsize=(7, 4))

    missing[missing > 0].plot(
        kind='bar',
        color='steelblue'
    )

    plt.title('Missing Values by Feature')
    plt.xlabel('Feature')
    plt.ylabel('Number of Missing Values')
    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        plot_dir / 'missing_values.png',
        dpi=300
    )

    plt.close()


    # Class distribution

    print('\n--- Class Distribution ---')

    class_counts = df['target'].value_counts().sort_index()

    print(class_counts.rename({
        0: 'Absence',
        1: 'Presence'
    }))

    print('\nClass distribution (%):')

    print(
        (class_counts / len(df) * 100)
        .rename({0: 'Absence', 1: 'Presence'})
        .round(2)
    )

    # Visualize target distribution
    plt.figure(figsize=(7, 4))

    ax = sns.countplot(
        data=df,
        x='target',
        color='steelblue'
    )

    ax.bar_label(ax.containers[0])

    plt.title('Heart Disease Class Distribution')
    plt.xlabel('Heart Disease Status')
    plt.ylabel('Number of Patients')
    plt.xticks([0, 1], ['Absence', 'Presence'])
    plt.tight_layout()

    plt.savefig(
        plot_dir / 'class_distribution.png',
        dpi=300
    )

    plt.close()


    # Feature distributions

    df_plot = df.copy()

    df_plot['Heart Disease'] = df_plot['target'].map({
        0: 'Absence',
        1: 'Presence'
    })

    # Compare age distributions by heart disease status
    plt.figure(figsize=(8, 5))

    sns.histplot(
        data=df_plot,
        x='age',
        hue='Heart Disease',
        bins=15,
        multiple='layer',
        alpha=0.5
    )

    plt.title('Age Distribution by Heart Disease Status')
    plt.xlabel('Age (Years)')
    plt.ylabel('Number of Patients')
    plt.tight_layout()

    plt.savefig(
        plot_dir / 'age_distribution.png',
        dpi=300
    )

    plt.close()

    # Compare cholesterol levels
    plt.figure(figsize=(7, 5))

    sns.boxplot(
        data=df_plot,
        x='Heart Disease',
        y='chol',
        order=['Absence', 'Presence'],
        color='steelblue'
    )

    plt.title('Cholesterol Levels by Heart Disease Status')
    plt.xlabel('Heart Disease Status')
    plt.ylabel('Cholesterol (mg/dL)')
    plt.tight_layout()

    plt.savefig(
        plot_dir / 'cholesterol_distribution.png',
        dpi=300
    )

    plt.close()

    # Compare maximum heart rate
    plt.figure(figsize=(7, 5))

    sns.boxplot(
        data=df_plot,
        x='Heart Disease',
        y='thalach',
        order=['Absence', 'Presence'],
        color='steelblue'
    )

    plt.title('Maximum Heart Rate by Heart Disease Status')
    plt.xlabel('Heart Disease Status')
    plt.ylabel('Maximum Heart Rate (bpm)')
    plt.tight_layout()

    plt.savefig(
        plot_dir / 'heart_rate_distribution.png',
        dpi=300
    )

    plt.close()


    # Correlation analysis

    plt.figure(figsize=(9, 7))

    sns.heatmap(
        df[NUMERIC + ['target']].corr(),
        annot=True,
        fmt='.2f',
        cmap='coolwarm',
        center=0,
        vmin=-1,
        vmax=1
    )

    plt.title('Numerical Feature Correlation Heatmap')
    plt.tight_layout()

    plt.savefig(
        plot_dir / 'correlation_heatmap.png',
        dpi=300
    )

    plt.close()


    # Dataset split

    X = df[FEATURES]
    y = df['target']

    # Split before preprocessing to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print('\n--- Train-Test Split ---')
    print('Training records:', len(X_train))
    print('Testing records:', len(X_test))


    # Preprocessing Pipeline

    # Fill missing numerical values and standardize features
    numeric_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # Fill missing categorical values and encode categories
    categorical_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ])

    # Combine numerical and categorical preprocessing
    prep = ColumnTransformer([
        ('numeric', numeric_pipe, NUMERIC),
        ('categorical', categorical_pipe, CATEGORICAL)
    ])

    # Combine preprocessing with the Random Forest classifier
    model = Pipeline([
        ('preprocessing', prep),
        ('classifier', RandomForestClassifier(
            n_estimators=100,
            max_depth=6,
            random_state=42
        ))
    ])


    # Train Classification Model

    model.fit(X_train, y_train)

    print('\n--- Model Training ---')
    print('Random Forest model trained successfully.')


    # Cross-validation

    # Evaluate model consistency with only the training data
    cv_scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=5,
        scoring='accuracy'
    )

    print('\n--- 5-Fold Cross-Validation ---')

    print('Fold scores:', cv_scores.round(3))
    print(f'Mean accuracy: {cv_scores.mean():.3f}')
    print(f'Standard deviation: {cv_scores.std():.3f}')

    # Visualize cross-validation results
    plt.figure(figsize=(7, 4))

    plt.bar(
        range(1, 6),
        cv_scores,
        color='steelblue',
        label='Fold Accuracy'
    )

    plt.axhline(
        cv_scores.mean(),
        color='red',
        linestyle='--',
        label=f'Mean Accuracy: {cv_scores.mean():.3f}'
    )

    plt.title('5-Fold Cross-Validation Accuracy')
    plt.xlabel('Fold')
    plt.ylabel('Accuracy')
    plt.xticks(range(1, 6))
    plt.ylim(0, 1)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        plot_dir / 'cross_validation.png',
        dpi=300
    )

    plt.close()


    # Model Evaluation

    # Generate predicted classes and probabilities
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        'Accuracy': accuracy_score(y_test, pred),
        'Precision': precision_score(
            y_test, pred, zero_division=0
        ),
        'Recall': recall_score(
            y_test, pred, zero_division=0
        ),
        'F1-score': f1_score(
            y_test, pred, zero_division=0
        ),
        'ROC-AUC': roc_auc_score(y_test, proba)
    }

    print('\n--- Model Evaluation ---')

    for name, value in metrics.items():
        print(f'{name}: {value:.3f}')

    # Confusion Matrix
    cm = confusion_matrix(
        y_test,
        pred,
        labels=[0, 1]
    )

    print('\nConfusion Matrix:')
    print(cm)

    # Classification Report
    report = classification_report(
        y_test,
        pred,
        labels=[0, 1],
        target_names=['Absence', 'Presence'],
        zero_division=0
    )

    print('\nClassification Report:')
    print(report)


    # Evaluation Visualizations

    # Visualize model evaluation metrics
    plt.figure(figsize=(8, 5))

    ax = sns.barplot(
        x=list(metrics.keys()),
        y=list(metrics.values()),
        color='steelblue'
    )

    ax.bar_label(
        ax.containers[0],
        fmt='%.3f'
    )

    plt.title('Random Forest Model Performance')
    plt.xlabel('Evaluation Metric')
    plt.ylabel('Score')
    plt.ylim(0, 1.1)
    plt.tight_layout()

    plt.savefig(
        plot_dir / 'model_performance.png',
        dpi=300
    )

    plt.close()

    # Confusion matrix visualization
    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=['Absence', 'Presence'],
        yticklabels=['Absence', 'Presence']
    )

    plt.title('Random Forest Confusion Matrix')
    plt.xlabel('Predicted Class')
    plt.ylabel('Actual Class')
    plt.tight_layout()

    plt.savefig(
        plot_dir / 'confusion_matrix.png',
        dpi=300
    )

    plt.close()

    # ROC curve
    fpr, tpr, thresholds = roc_curve(y_test, proba)

    plt.figure(figsize=(7, 5))

    plt.plot(
        fpr,
        tpr,
        color='steelblue',
        label=f"Random Forest (AUC = {metrics['ROC-AUC']:.3f})"
    )

    # Reference line for random classification
    plt.plot(
        [0, 1],
        [0, 1],
        linestyle='--',
        color='grey',
        label='Random Classifier'
    )

    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.xlim(0, 1)
    plt.ylim(0, 1.05)
    plt.legend(loc='lower right')
    plt.tight_layout()

    plt.savefig(
        plot_dir / 'roc_curve.png',
        dpi=300
    )

    plt.close()


    # Feature importance

    # Get feature names after preprocessing
    feature_names = model.named_steps[
        'preprocessing'
    ].get_feature_names_out()

    # Get Random Forest feature importance scores
    importance = model.named_steps[
        'classifier'
    ].feature_importances_

    feature_importance = pd.Series(
        importance,
        index=feature_names
    ).sort_values(ascending=False)

    print('\n--- Top 10 Important Features ---')

    print(feature_importance.head(10).round(4))

    # Top 10 transformed features
    plt.figure(figsize=(9, 6))

    feature_importance.head(10).sort_values().plot(
        kind='barh',
        color='steelblue'
    )

    plt.title('Top 10 Transformed Feature Importances')
    plt.xlabel('Importance Score')
    plt.ylabel('Feature')
    plt.tight_layout()

    plt.savefig(
        plot_dir / 'feature_importance.png',
        dpi=300
    )

    plt.close()


    # Store evaluation results

    model.evaluation_ = {
        'metrics': metrics,
        'matrix': cm,
        'report': report,
        'train_size': len(X_train),
        'test_size': len(X_test),
        'cv_scores': cv_scores,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'feature_importance': feature_importance
    }


    # Save the trained model

    joblib.dump(
        model,
        BASE / 'classification_model.joblib',
        compress=3
    )


    # Verify the saved model by reloading the saved pipeline
    saved = joblib.load(
        BASE / 'classification_model.joblib'
    )

    # Verify that the predictions remain the same
    assert (saved.predict(X_test) == pred).all()

    print('\n--- Model Serialization ---')
    print('Model saved and reload verified.')

    print('\nVisualizations saved to:')
    print(plot_dir)


# Run training script

if __name__ == '__main__':
    main()