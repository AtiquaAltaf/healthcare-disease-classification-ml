# Healthcare Disease Classification & Billing Analysis Pipeline

A supervised machine learning workflow developed during an AI/ML internship, built on a structured healthcare dataset (~55,500 records) to explore multi-class medical condition classification (`6` classes) and billing-related analysis.

## Repository Contents
- `Disease_Classification_ML_Project.ipynb`: Data preprocessing, feature encoding, model training/tuning (`LogisticRegression`, `KNeighborsClassifier`, `RandomForestClassifier`), and test-set evaluation.

## My Contributions (Internship Scope)
This project was completed collaboratively within an internship workflow. My assigned contributions focused on:
- **Data Preprocessing & Feature Encoding:** Handled missing values, dropped non-predictive identifier columns, applied categorical encoding (`OneHotEncoder` and target encoding for high-cardinality features such as `Hospital`), and used `StandardScaler` carefully to avoid data leakage.
- **Model Benchmarking & Evaluation:** Assisted in evaluating multi-class models (`LogisticRegression`, `KNeighborsClassifier`, `RandomForestClassifier`) using confusion matrices and classification reports, analyzing class-level precision/recall trade-offs and diagnosing linear model limitations.

*(Note: End-to-end UI/app deployment was outside my core assigned scope.)*

## Key Results Summary
- **Logistic Regression:** ~16%–17% accuracy; struggled with class separability across the 6 medical conditions.
- **K-Nearest Neighbors (`KNeighborsClassifier`):** ~26% validation accuracy after tuning (`metric='manhattan'`, `n_neighbors=3`, `weights='distance'`).
- **Random Forest (`RandomForestClassifier`):** Best performing model (~27.3% test set accuracy / ~0.27 macro & weighted F1 across 8,325 test samples).

## Disclaimer
This project is for educational and experimental machine learning demonstration purposes only and is **not** intended for clinical or medical diagnosis.
