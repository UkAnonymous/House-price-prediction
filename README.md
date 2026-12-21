# 🏠 PriceWise – House Price Prediction App

## 📌 Project Overview

PriceWise is a Machine Learning-based web application that predicts house prices using the California Housing dataset. It uses a trained Random Forest/selected regression model and provides an interactive interface where users can enter house details and receive an estimated property price.

This project was developed as part of my Week 3 Machine Learning Internship at SkillMe.

## 🎯 Objectives

- Build an interactive house price prediction application using Streamlit.
- Integrate the trained Machine Learning model from Week 2.
- Allow users to enter house features using sliders.
- Display predicted house prices in dollars.
- Validate user inputs and handle errors.
- Visualize house price distribution using a histogram.

## 🛠️ Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Joblib

## 📊 Dataset

**California Housing Dataset**

The project uses the California Housing dataset, which contains information about houses and their surrounding areas.

The original features include:

1. MedInc – Median income
2. HouseAge – Average house age
3. AveRooms – Average number of rooms
4. AveBedrms – Average number of bedrooms
5. Population – Population of the area
6. AveOccup – Average occupancy
7. Latitude – Geographic latitude
8. Longitude – Geographic longitude

### Feature Engineering

An additional feature, Bedroom_Ratio, was created in Week 2.

Formula:

`Bedroom_Ratio = AveBedrms / AveRooms`

The application calculates this feature automatically to maintain compatibility with the trained model.

## 🤖 Machine Learning Model

The trained model was developed and evaluated in Week 2.

The model was saved using Joblib:

`price_model.joblib`

The Streamlit application loads this saved model and uses it to generate predictions.

## ✨ Application Features

- Interactive sliders for entering house details.
- Instant house price predictions.
- Estimated price displayed in dollars.
- Histogram showing the distribution of house prices.
- Input validation to prevent invalid values.
- Error handling when the saved model file is missing.
- Cached model loading for improved performance.

## 📂 Project Structure

```text
PriceWise/
│
├── app.py
├── price_model.joblib
├── requirements.txt
├── README.md
└── Week2_House_Price_Prediction.ipynb
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_LINK
```

### 2. Navigate to the project folder

```bash
cd PriceWise
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

The application will open in your default web browser.

## 🧪 Testing

The application should be tested with different input combinations:

1. Normal house feature values.
2. Low-income area values.
3. High-income area values.
4. Extreme feature values.
5. Invalid bedroom-to-room combinations.

Additional checks:

- Verify that changing sliders updates the prediction.
- Compare an application prediction with the corresponding notebook prediction.
- Temporarily remove the model file to verify error handling.
- Restore the model file after testing.

## 📈 Week 3 Learning Outcomes

Through this project, I learned:

- How to build interactive web applications using Streamlit.
- How to integrate a saved Machine Learning model into a web application.
- How to maintain the correct feature names and order during prediction.
- How to perform input validation.
- How to handle missing model files.
- How to visualize predictions using Matplotlib.

## 🚀 Future Improvements

- Deploy the application online.
- Add a comparison feature for two different houses.
- Improve the user interface.
- Experiment with additional Machine Learning algorithms.

## 👨‍💻 Author

**Sahil Sutar**

Machine Learning Intern – SkillMe

**Project:** PriceWise – House Price Prediction App"# House-price-prediction" 
