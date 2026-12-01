# Machine Learning-Based User Authentication Using Keystroke Dynamics

A machine learning-based behavioral biometric authentication system that analyzes typing patterns to distinguish an enrolled user from impostors.

**GitHub Repository:** [keystroke-dynamics-authentication](https://github.com/khushik-dev/keystroke-dynamics-authentication)

---

## 1. Project Overview

Traditional password authentication verifies what a user types, but does not examine how the password is typed. Passwords can be stolen, reused, shared or observed through shoulder surfing.

Keystroke dynamics introduces a behavioral biometric layer by analyzing the timing patterns associated with typing.

This project develops a machine learning authentication prototype that evaluates whether a submitted keystroke timing pattern resembles that of an enrolled user.

The system uses the CMU Keystroke Dynamics Benchmark and focuses on enrolled subject `s002`.

- Class 1: Genuine user (`s002`)
- Class 0: Impostor (other subjects)
- Fixed password: `.tie5Roanl`
- Input features: 31 keystroke timing measurements
- Production classifier: Random Forest
- Backend: FastAPI

The project also incorporates input validation, experiment tracking, automated testing, Docker containerization and a GitHub Actions workflow.

**Scope clarification:** The current web interface accepts manually entered feature values and provides genuine/impostor sample presets. It does not currently implement live keyboard-event capture or continuous authentication.

## 2. How Keystroke Dynamics Works

The system analyzes three categories of timing measurements:

| Feature | Meaning |
|---|---|
| Hold Time (H) | Time between pressing and releasing a key |
| Down-Down (DD) | Time between pressing two consecutive keys |
| Up-Down (UD) | Time between releasing one key and pressing the next |

These measurements form a behavioral typing profile.

### Feature distribution

| Feature category | Number of features |
|---|---:|
| Hold Time (H) | 11 |
| Down-Down (DD) | 10 |
| Up-Down (UD) | 10 |
| **Total** | **31** |

The 31 features describe the timing behavior associated with the password `.tie5Roanl` and its Enter keypress.

### Handling negative Up-Down values

Negative UD values can occur when a user presses the next key before releasing the previous key. This behavior is known as key rollover.

The dataset contains 22,118 negative UD measurements, approximately 10.84% of all UD entries.

These values represent overlapping keypresses and should not automatically be treated as invalid data.

The input validation schema therefore permits negative UD values within the configured range.

## 3. Dataset

The project uses the **CMU Keystroke Dynamics Benchmark**.

**Dataset file:** `DSL-StrongPasswordData.csv`

**Research reference:**

Killourhy, K. S., & Maxion, R. A. (2009). *Comparing Anomaly-Detection Algorithms for Keystroke Dynamics*. IEEE/IFIP International Conference on Dependable Systems & Networks.

[Read the research paper](https://doi.org/10.1109/DSN.2009.5270346)

### Dataset statistics

| Property | Value |
|---|---:|
| Total records | 20,400 |
| Total columns | 34 |
| Subjects | 51 |
| Sessions per subject | 8 |
| Repetitions per subject | 400 |
| Timing features | 31 |
| Password | `.tie5Roanl` |

Each subject completed 50 repetitions in each of eight sessions.

### Enrolled user

Subject `s002` is treated as the genuine user.

All other 50 subjects are treated as impostors.

### Temporal evaluation protocol

To evaluate the system on previously unseen typing sessions, the dataset is divided chronologically:

| Dataset partition | Sessions | Records | Purpose |
|---|---|---:|---|
| Training | 1–3 | 7,650 | Model training |
| Validation | 4 | 2,550 | Threshold calibration |
| Holdout testing | 5–8 | 10,200 | Final evaluation |

This separation helps evaluate performance under changes in typing behavior across sessions.

## 4. System Architecture

The project follows a structured machine learning workflow inspired by the Brainmentors `mlops-starter` reference architecture.

```mermaid
flowchart TD
    A["CMU Keystroke Dataset"] --> B["Temporal Session Split"]
    B --> C["Training: Sessions 1–3"]
    B --> D["Validation: Session 4"]
    B --> E["Holdout: Sessions 5–8"]

    C --> F["StandardScaler"]
    F --> G["Machine Learning Experiments"]
    G --> H["Random Forest Classifier"]

    D --> I["Threshold Calibration"]
    H --> J["Serialized Model"]
    I --> K["Paired Decision Threshold"]
    J --> L["FastAPI Application"]
    K --> L

    L --> M["Pydantic Input Validation"]
    M --> N["Authentication Prediction"]
    N --> O["Prediction Logging"]
    O --> P["Drift Monitoring"]

    L --> Q["Web Interface"]
    L --> R["REST API"]
```

### Main components

| Component | Responsibility |
|---|---|
| Dataset pipeline | Loads and prepares keystroke timing data |
| StandardScaler | Normalizes input features |
| Model training | Trains and evaluates classifiers |
| MLflow | Tracks experimental runs and metrics |
| FastAPI | Serves authentication predictions |
| Pydantic | Validates incoming feature values |
| Web interface | Allows manual feature input and sample testing |
| Monitoring | Records predictions and supports drift checks |
| Pytest | Tests application behavior |
| Docker | Packages the application |
| GitHub Actions | Automates CI checks |

**Production preprocessing:** The serving Random Forest pipeline uses StandardScaler with all 31 features. It does not use PCA.

## 5. Machine Learning Models and Experiments

Four experimental configurations were evaluated:

1. Logistic Regression
2. Balanced Logistic Regression
3. Random Forest
4. Support Vector Machine with RBF kernel

The experiments are tracked using MLflow with a local SQLite tracking database.

**Tracking URI:** `sqlite:///mlflow.db`

**Experiment name:** `Keystroke-Authentication`

### Experimental results

The following are the reported holdout results for Sessions 5–8.

| Model | Accuracy | FAR | FRR | ROC-AUC | EER |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 97.90% | 0.15% | 99.50% | 0.9017 | 17.00% |
| Balanced Logistic Regression | 89.79% | 9.91% | 25.00% | 0.9161 | 14.44% |
| Random Forest | 87.12% | 12.05% | 54.50% | 0.8582 | 20.03% |
| SVM (RBF) | 94.57% | 4.88% | 33.00% | 0.8223 | 22.91% |

*Note: Verify the Balanced Logistic Regression EER against the corresponding MLflow run before publishing these figures.*

### Understanding the results

Accuracy alone is not sufficient for evaluating an authentication system because the dataset is highly imbalanced.

The holdout test set contains:

- 200 genuine attempts
- 10,000 impostor attempts

The unweighted Logistic Regression baseline achieved 97.90% accuracy but had a 99.50% False Rejection Rate. This means it rejected nearly all genuine login attempts despite its apparently high accuracy.

Balanced Logistic Regression improved genuine-user recognition by accounting for class imbalance.

### Why Random Forest was retained as the serving model

Balanced Logistic Regression achieved the strongest reported ROC-AUC and EER among the evaluated configurations. SVM achieved the lowest reported False Acceptance Rate.

Random Forest was retained as the serving model because:

- It provides tree-based feature importance.
- It supports the project's intended feature-analysis workflow.
- It follows the selected reference architecture.
- Its serialized model and calibrated threshold are retained as a paired artifact.

This is an implementation and design choice, not a claim that Random Forest achieved the best performance across all metrics.

## 6. Production Random Forest Configuration

The serving model uses the following configuration:

| Parameter | Value |
|---|---|
| Algorithm | Random Forest Classifier |
| Number of estimators | 100 |
| Maximum depth | 6 |
| Class weight | `balanced` |
| Random state | 42 |
| Preprocessing | StandardScaler |
| Input features | 31 |
| PCA | Not used |

### Threshold calibration

The model is trained using Sessions 1–3. Session 4 is used to calibrate the decision threshold.

The serialized model and threshold are kept paired to preserve the relationship between the fitted model and its calibration data.

The production decision threshold is approximately:

`0.1094101648`

The model is not refitted using Session 4 after threshold calibration. This preserves the original training and validation separation.

### Holdout performance

| Metric | Result |
|---|---:|
| Accuracy | 87.12% |
| False Acceptance Rate | 12.05% |
| False Rejection Rate | 54.50% |
| ROC-AUC | 0.8582 |
| EER | Approximately 20.03% |

### Confusion matrix

| | Predicted Genuine | Predicted Impostor |
|---|---:|---:|
| Actual Genuine | 91 | 109 |
| Actual Impostor | 1,205 | 8,795 |

These results demonstrate the trade-off between accepting legitimate users and rejecting impostors. The high false-rejection rate is an important limitation of the current serving configuration.

## 7. Running the Project Locally

### Prerequisites

- Python 3.11 or later
- Git
- pip

### Clone the repository

```bash
git clone https://github.com/khushik-dev/keystroke-dynamics-authentication.git

cd keystroke-dynamics-authentication
```

### Create a virtual environment

**Windows:**

```bash
python -m venv venv
venv\Scripts\activate
```

**Linux/macOS:**

```bash
python -m venv venv
source venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

## 8. Model Training and MLflow

### Train the baseline Logistic Regression model

```bash
python train.py --model_type logistic_regression
```

### Train Balanced Logistic Regression

```bash
python train.py --model_type logistic_regression_balanced --tune_threshold
```

### Train and save Random Forest

```bash
python train.py --model_type random_forest --n_estimators 100 --max_depth 6 --tune_threshold --save_model
```

### Launch MLflow

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open the MLflow interface:

```text
http://localhost:5000
```

Use the interface to compare recorded model experiments and their evaluation metrics.

## 9. Web Application and REST API

The application uses FastAPI to expose the trained authentication model.

### Start the application

```bash
uvicorn app:app --reload --port 8000
```

### Access the application

| Service | Address |
|---|---|
| Web interface | [http://localhost:8000](http://localhost:8000) |
| Swagger API documentation | [http://localhost:8000/docs](http://localhost:8000/docs) |
| Health endpoint | [http://localhost:8000/health](http://localhost:8000/health) |

### API endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Returns application and model health information |
| `/predict` | POST | Accepts 31 timing features and returns an authentication prediction |
| `/api/sample/genuine` | GET | Provides a genuine-user sample |
| `/api/sample/impostor` | GET | Provides an impostor sample |

The prediction response includes authentication status, match score, decision threshold and diagnostic information.

### Input validation

Pydantic validates incoming feature values against the configured data contract.

Invalid or missing feature values are rejected with an HTTP 422 response.

Negative UD values within the permitted range are accepted to accommodate natural key rollover.

## 10. Automated Testing

The project includes six Pytest tests.

Run the tests using:

```bash
pytest -v --tb=short
```

### Test coverage

| Test | Purpose |
|---|---|
| `test_health_endpoint` | Checks the health endpoint |
| `test_ui_index_page` | Checks that the web interface loads |
| `test_domain_logic_genuine_vs_impostor` | Tests genuine and impostor prediction behavior |
| `test_invalid_input_missing_field_returns_422` | Tests missing feature validation |
| `test_boundary_validation_out_of_range_returns_422` | Tests out-of-range feature validation |
| `test_negative_ud_rollover_accepted` | Confirms valid negative UD values are accepted |

## 11. Docker Containerization

The project includes a Dockerfile based on `python:3.11-slim`.

### Build the image

```bash
docker build -t keystroke-auth .
```

### Run the container

```bash
docker run -d -p 8000:8000 --restart unless-stopped keystroke-auth
```

### Check application health

```bash
curl http://localhost:8000/health
```

Docker provides a consistent environment for running the FastAPI application.

**Note:** Containerization does not by itself mean the application has been deployed to a public cloud or production server.

## 12. Continuous Integration

The project includes a GitHub Actions workflow:

`.github/workflows/ci.yml`

The workflow is configured to run on pushes to the `main` branch.

Its checks include:

1. Setting up Python 3.11.
2. Installing project dependencies.
3. Checking application imports.
4. Running a baseline training step.
5. Executing the Pytest suite.
6. Running the data drift check script.

This helps identify integration and testing issues during development.

## 13. Data Drift Monitoring

The project includes a drift-monitoring script:

```bash
python monitoring/drift_check.py
```

The monitoring workflow compares recent prediction inputs against baseline data using a two-sample Kolmogorov–Smirnov (KS) test.

Prediction records are stored in:

```text
monitoring/prediction_logs.jsonl
```

The drift report is generated at:

```text
monitoring/drift_report.json
```

The committed drift report is a demonstration snapshot. Its `DRIFT_DETECTED` state reflects a simulated test batch and should not be interpreted as evidence of permanent biometric degradation or a live production incident.

## 14. Limitations and Future Work

### Current limitations

- **Fixed-text dependency:** The system is designed around a fixed password rather than unrestricted typing.
- **False rejection:** The serving Random Forest configuration has a high holdout False Rejection Rate.
- **Typing variation:** Fatigue, stress, injury and changes in typing habits may affect keystroke timing.
- **Hardware variation:** Different keyboards can produce different timing patterns.
- **Manual feature input:** The current frontend uses manually supplied feature values and sample presets rather than live keyboard-event capture.
- **Evaluation scope:** The results are based on the CMU benchmark and should not be assumed to represent performance across all real-world users and devices.

### Future improvements

- Implement live keyboard-event capture.
- Support continuous and free-text authentication.
- Investigate Siamese neural networks and other deep learning approaches.
- Develop adaptive model retraining for behavioral changes.
- Improve the balance between False Acceptance Rate and False Rejection Rate.
- Evaluate performance across different keyboard hardware and real-world user populations.

## 15. References

### Research reference

Killourhy, K. S., & Maxion, R. A. (2009). *Comparing Anomaly-Detection Algorithms for Keystroke Dynamics*. IEEE/IFIP International Conference on Dependable Systems & Networks.

[https://doi.org/10.1109/DSN.2009.5270346](https://doi.org/10.1109/DSN.2009.5270346)

### Dataset

Carnegie Mellon University, Keystroke Dynamics Benchmark:

`DSL-StrongPasswordData.csv`

---

**AI Tool Disclosure:** AI coding assistants were used for selected coding assistance, debugging support and documentation formatting. The project implementation, experimental results and technical explanations should be reviewed and understood by the project maintainer.
