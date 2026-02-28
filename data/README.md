# Dataset Instructions

## How to Download Real Dataset from Kaggle

### Option 1: Manual Download (Easiest)

1. Go to: https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset
2. Click "Download" button (you may need to create a free Kaggle account)
3. Extract the ZIP file
4. Rename the CSV file to `employee_data.csv`
5. Place it in this `data/` folder

### Option 2: Using Kaggle API

```bash
# Install Kaggle CLI
pip install kaggle

# Download dataset
kaggle datasets download -d pavansubhasht/ibm-hr-analytics-attrition-dataset

# Extract and rename
unzip ibm-hr-analytics-attrition-dataset.zip
move WA_Fn-UseC_-HR-Employee-Attrition.csv data/employee_data.csv
```

### Option 3: Alternative Datasets

1. **HR Analytics: Job Change of Data Scientists**
   - https://www.kaggle.com/datasets/arashnic/hr-analytics-job-change-of-data-scientists

2. **Employee Attrition Dataset**
   - https://www.kaggle.com/datasets/patelprashant/employee-attrition

## After Downloading

Train the model with your new dataset:
```bash
venv\Scripts\activate.bat
python manage.py train_model --data data/employee_data.csv
```

## Required Columns

Your CSV should include:
- Age
- Gender
- Department
- JobRole
- YearsAtCompany
- MonthlyIncome
- JobSatisfaction (1-4 scale)
- WorkLifeBalance (1-4 scale)
- EnvironmentSatisfaction (1-4 scale)
- Attrition (Yes/No)

A sample dataset is provided as `sample_employee_data.csv` for testing.
