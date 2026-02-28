# Algonive_Employee_Attrition_Prediction

## 🎯 Algonive Internship Project - Machine Learning Domain

A Django-based machine learning application that predicts employee attrition risk using 12 key features from HR Analytics data. This project demonstrates end-to-end ML implementation with a professional web interface.

[![Python](https://img.shields.io/badge/Python-3.x-blue.svg)](https://www.python.org/)
[![Django](https://img.shields.io/badge/Django-6.0.2-green.svg)](https://www.djangoproject.com/)
[![ML](https://img.shields.io/badge/ML-scikit--learn-orange.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Features

- **ML-Powered Predictions**: Uses Logistic Regression model trained on 1,480+ employee records
- **Interactive Dashboard**: Real-time analytics with risk distribution charts
- **Advanced Analytics**: Model performance metrics and data visualizations
- **Key Insights**: Dynamic recommendations based on actual data analysis
- **12 Critical Features**: Optimized feature set across 5 categories
- **Dark Mode**: Professional UI with theme toggle
- **Responsive Design**: Works on desktop and mobile devices

## Tech Stack

- **Backend**: Django 6.0.2, Python 3.x
- **ML**: scikit-learn, pandas, numpy
- **Frontend**: HTML5, CSS3, JavaScript, Chart.js
- **Database**: SQLite


## 🚀 Installation

1. **Clone the repository**
```bash
git clone https://github.com/Rohit-Yadav09/Algonive_Employee_Attrition_Prediction.git
cd Algonive_Employee_Attrition_Prediction
```

2. **Create virtual environment**
```bash
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Linux/Mac
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Run migrations**
```bash
python manage.py makemigrations
python manage.py migrate
```

5. **Create superuser**
```bash
python manage.py createsuperuser
```

6. **Train ML model**
```bash
python -c "from predictor.ml_model import AttritionPredictor; p = AttritionPredictor(); p.train_model()"
```

7. **Run server**
```bash
python manage.py runserver 8001
```

8. **Access application**
```
http://127.0.0.1:8001
```

## Project Structure

```
attrition_project/
├── attrition_project/      # Django project settings
├── predictor/              # Main application
│   ├── models.py          # Employee model (38 fields)
│   ├── views.py           # Views with dynamic recommendations
│   ├── ml_model.py        # ML training and prediction
│   └── templates/         # HTML templates
│       ├── dashboard.html
│       ├── analytics.html
│       ├── insights.html
│       ├── predict.html
│       └── login.html
├── data/
│   └── HR_Analytics.csv   # Training dataset (1,470 records)
├── models/                # Saved ML models
├── manage.py
└── requirements.txt
```

## Key Features Used for Prediction

### 12 Optimized Features (Balanced across 5 categories):

**1. Compensation (29.8% importance)**
- Monthly Income
- Daily Rate
- Monthly Rate

**2. Experience (21.4% importance)**
- Total Working Years
- Years at Company
- Years with Current Manager

**3. Satisfaction (13.1% importance)**
- Environment Satisfaction
- Job Involvement

**4. Demographics (13.5% importance)**
- Age
- Marital Status

**5. Work Environment (22.3% importance)**
- Over Time
- Distance From Home

## 📊 Model Performance

- **Algorithm**: Logistic Regression
- **Accuracy**: 86.49%
- **Training Data**: 1,470 employee records
- **Features**: 12 key features (optimized from 38)
- **Cross-validation**: Implemented for robust performance


## 👨‍💻 About This Project

This project was developed as part of the **Algonive Internship Program** in the Machine Learning domain. It demonstrates:
- End-to-end ML pipeline development
- Django web application development
- Data preprocessing and feature engineering
- Model training and evaluation
- Interactive data visualization
- Professional UI/UX design

## 📝 Learning Outcomes

- Implemented supervised learning for classification
- Built RESTful web application with Django
- Performed feature selection and optimization
- Created interactive dashboards with Chart.js
- Deployed ML models in production environment
- Applied software engineering best practices

## Usage

### 1. Dashboard
- View overall attrition statistics
- Risk distribution charts
- Department-wise analysis
- Recent predictions

### 2. Analytics
- Model performance comparison
- Salary vs attrition analysis
- Age group analysis
- Feature correlation matrix

### 3. Insights
- Top 6 critical retention factors
- Income impact analysis
- Tenure impact analysis
- Dynamic recommendations based on data

### 4. Predict
- Enter employee data (12 fields)
- Get instant attrition risk prediction
- Receive personalized recommendations

## Dynamic Recommendations

The system generates intelligent recommendations based on:
- Top feature importance analysis
- Income gap identification
- High-risk tenure periods
- Department-specific issues
- Feature-based strategic initiatives

## API Endpoints

- `/` - Dashboard
- `/analytics/` - Advanced analytics
- `/insights/` - Key retention factors
- `/predict/` - Prediction form
- `/login/` - User authentication
- `/logout/` - Logout

## Database Schema

**Employee Model** (38 fields total, 12 required for prediction):
- Personal: Age, Gender, Marital Status
- Compensation: Monthly Income, Daily Rate, Monthly Rate
- Experience: Total Working Years, Years at Company, etc.
- Satisfaction: Job Satisfaction, Environment Satisfaction, etc.
- Work: Over Time, Distance From Home, etc.
- Prediction: Attrition Risk (0.0 - 1.0)

## Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Open Pull Request



## 📧 Contact

**Developed by**: Rohit Yadav
**LinkedIn**:   
**Email**: ry6621032@gmail.com
**Internship**: Algonive - Machine Learning Domain

## 🙏 Acknowledgments

- **Algonive** for the internship opportunity and guidance
- HR Analytics dataset from Kaggle
- Chart.js for visualizations
- Django framework
- scikit-learn for ML capabilities

---

**⭐ If you found this project helpful, please give it a star!**

**#Algonive #MachineLearning #Django #Python #DataScience #Internship**
