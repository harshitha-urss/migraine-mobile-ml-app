# Python Programming and Applied Machine Learning Internship Projects

Two machine learning projects developed as part of my **Python Programming and Applied Machine Learning Internship at Karunadu Technologies Pvt. Ltd.**

These projects demonstrate the application of machine learning algorithms to classification problems, integrated with a Django web application.

## Projects

### 1. Migraine Type Classification

A machine learning web application that predicts a migraine category based on user-provided age and symptom-related information.

**Key Features**
- User-friendly web interface for entering symptoms.
- Data preprocessing and categorical encoding.
- Training and comparison of multiple classification algorithms.
- Automatic selection of the best-performing model.
- Integration of the trained model with Django.

**Algorithms Used**
- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- K-Nearest Neighbors (KNN)

**Best Model:** Logistic Regression

**Test Accuracy:** 92.50%

### 2. Mobile Phone Price Classification

A machine learning web application that predicts a mobile phone price category based on its technical specifications.

**Key Features**
- Input form for mobile phone specifications.
- Data cleaning and preprocessing.
- Training and comparison of multiple classification algorithms.
- Selection of the best-performing model.
- Integration with Django for web-based predictions.

**Algorithms Used**
- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- K-Nearest Neighbors (KNN)

**Best Model:** K-Nearest Neighbors (KNN)

**Test Accuracy:** 94.25%

## Technologies Used

- **Programming Language:** Python
- **Web Framework:** Django
- **Machine Learning:** Scikit-learn
- **Data Processing:** Pandas, NumPy
- **Model Serialization:** Joblib
- **Frontend:** HTML, CSS, Bootstrap
- **Version Control:** Git, GitHub
- **Deployment Platform:** Render

## Model Evaluation Results

Both projects use an 80:20 train-test split with `random_state=42`.

| Project | Algorithm | Accuracy |
|---|---|---:|
| Migraine Classification | Logistic Regression | 92.50% |
| Migraine Classification | Decision Tree | 88.75% |
| Migraine Classification | Random Forest | 90.00% |
| Migraine Classification | KNN | 77.50% |
| Mobile Price Classification | Logistic Regression | 72.00% |
| Mobile Price Classification | Decision Tree | 82.75% |
| Mobile Price Classification | Random Forest | 89.00% |
| Mobile Price Classification | KNN | 94.25% |

*Note: These are the results obtained during the reported training runs. Results may vary if the models are retrained.*

## Project Workflow

1. Load the dataset using Pandas.
2. Clean the data and prepare the features.
3. Split the dataset into training and testing sets.
4. Train multiple classification algorithms.
5. Evaluate models using accuracy.
6. Select the best-performing model.
7. Save the trained model using Joblib.
8. Integrate the model into a Django web application.
9. Accept user inputs and display predictions.

## Installation and Setup

### Prerequisites

- Python 3.10
- pip
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/harshitha-urss/migraine-mobile-ml-app.git
cd migraine-mobile-ml-app
```

### 2. Create a Virtual Environment

On Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

Run this command from the directory containing the appropriate `requirements.txt` file:

```bash
pip install -r requirements.txt
```

### 4. Start the Django Application

Navigate to the directory containing `manage.py` and run:

```bash
python manage.py runserver
```

Open the application at:

http://127.0.0.1:8000/

## Model Training

To train the mobile phone price classification model:

```bash
python train_mobile.py
```

To train the migraine classification model:

```bash
python train_model.py
```

Run these scripts from the directory where the dataset paths are configured. The scripts train and evaluate the models and save the selected models and associated feature information using Joblib.

## Deployment

The Django application is configured for deployment using Render.

Live Application: https://migraine-mobile-ml-app.onrender.com

*The application link is subject to successful deployment and service availability.*

## Limitations

- Model performance depends on the quality and representativeness of the datasets.
- Test accuracy does not guarantee performance on unseen real-world data.
- The migraine classifier is an educational project and must not be used as a substitute for professional medical diagnosis.
- Mobile phone price predictions represent dataset-defined price categories, not guaranteed current market prices.

## Learning Outcomes

Through these projects, I gained practical experience in:

- Data preprocessing and feature preparation.
- Supervised machine learning classification.
- Training and comparing multiple algorithms.
- Model evaluation using accuracy.
- Saving and loading trained models.
- Django web application development.
- Integrating machine learning models into a web interface.
- Git, GitHub, and deployment configuration.

## Acknowledgements

Developed as part of the **Python Programming and Applied Machine Learning Internship at Karunadu Technologies Pvt. Ltd.**

**Author:** Harshitha M. V.  
**Department:** Artificial Intelligence and Machine Learning  
**Institution:** Acharya Institute of Technology, Bengaluru
