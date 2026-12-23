# 🏠 PriceWise – House Price Prediction App

An interactive Machine Learning application that predicts California house prices using a trained Random Forest model. PriceWise allows users to explore house-price predictions, understand important features and analyse how changing individual features affects predicted prices.

## 🚀 Live Demo

**Streamlit Application:**  
https://house-price-prediction-mhkszj3z6auuf7mqwcpbcc.streamlit.app/

**GitHub Repository:**  
https://github.com/UkAnonymous/House-price-prediction

## 📌 Project Overview

PriceWise is a house price prediction project developed as part of my remote Machine Learning internship at SkillMe.

The project uses the California Housing Dataset and a Random Forest Regressor to estimate house prices based on different housing and geographical features.

The application provides an interactive interface where users can enter house details, view predicted prices, explore what-if scenarios and understand the factors influencing model predictions.

## ✨ Features

- **House Price Prediction:** Predicts estimated house prices using a trained Random Forest model.
- **Interactive Input Sliders:** Allows users to adjust housing features through the Streamlit sidebar.
- **What-if Explorer:** Shows how predicted house prices change when one selected feature is varied across 30 values.
- **California Housing Map:** Displays 2,000 geographical observations using latitude and longitude.
- **Feature Importance:** Visualizes the most influential features used by the Random Forest model.
- **Prediction Visualization:** Displays the predicted price alongside the house price distribution.
- **Input Validation:** Handles invalid input values and missing model files.
- **Interactive Dashboard:** Provides a simple and user-friendly interface.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Scikit-learn | Machine Learning |
| Random Forest Regressor | House price prediction |
| Joblib | Saving and loading the trained model |
| Streamlit | Web application development |

## 📊 Dataset

**California Housing Dataset**

The project uses the California Housing Dataset, which contains housing and geographical information based on 1990 U.S. Census data.

### Dataset Features

- MedInc – Median income
- HouseAge – Median house age
- AveRooms – Average number of rooms
- AveBedrms – Average number of bedrooms
- Population – Population of the block group
- AveOccup – Average household occupancy
- Latitude – Geographical latitude
- Longitude – Geographical longitude

### Feature Engineering

An additional feature called `Bedroom_Ratio` was created:

`Bedroom_Ratio = AveBedrms / AveRooms`

This feature represents the ratio of average bedrooms to average rooms.

## 🤖 Machine Learning Model

The project uses a **Random Forest Regressor** for house price prediction.

The model was trained using the California Housing Dataset and evaluated using regression evaluation techniques.

The trained model is saved using Joblib as:

`price_model.joblib`

The saved model is loaded by the Streamlit application to generate predictions without retraining every time the application runs.

### Model Feature Importance

The trained model produced the following top three feature-importance scores:

| Feature | Importance |
|---|---:|
| MedInc | 55.99% |
| AveOccup | 13.67% |
| Latitude | 8.10% |

Median income was the most influential feature in the model according to these importance scores.

*Note: Feature importance describes the model's use of features and does not establish real-world causation.*

## 📁 Project Structure

```text
House-price-prediction/
│
├── app.py
├── price_model.joblib
├── requirements.txt
├── README.md
└── house_price_prediction (4).ipynb
```

## ⚙️ Installation and Setup

Follow these steps to run PriceWise on your local computer.

### 1. Clone the Repository

```bash
git clone https://github.com/UkAnonymous/House-price-prediction.git
```

### 2. Navigate to the Project Folder

```bash
cd House-price-prediction
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment on Windows:

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Run the Streamlit Application

```bash
streamlit run app.py
```

### 6. Open the Application

Open the following address in your browser if it does not open automatically:

```text
http://localhost:8501
```

**Important:** Keep `price_model.joblib` in the same project directory as `app.py`. Use a compatible scikit-learn version matching the environment used to save the model.

## 📸 Application Screenshots

Add your actual application screenshots here after saving them in a folder named `screenshots`.

### 1. House Price Prediction Dashboard

![PriceWise Dashboard](screenshots/dashboard.png)

### 2. What-if Price Explorer

![What-if Explorer](screenshots/what-if.png)

### 3. California Housing Map

![California Housing Map](screenshots/map.png)

### 4. Feature Importance

![Feature Importance](screenshots/feature-importance.png)

## 📈 Week 2 Model Evaluation

The model development stage included Decision Tree depth experiments, Random Forest training and cross-validation.

Add your actual Week 2 evaluation results below:

| Model | Evaluation Metric | Result |
|---|---|---|
| Decision Tree (Depth 3) | MAE | Add actual result |
| Decision Tree (Depth 5) | MAE | Add actual result |
| Decision Tree (Depth 10) | MAE | Add actual result |
| Decision Tree (Depth 20) | MAE | Add actual result |
| Random Forest | MAE | Add actual result |
| Random Forest | 5-Fold CV MAE | Add actual result |

## ⚠️ Limitations

- Predictions are estimates and not actual property valuations.
- The dataset represents California housing observations based on 1990 census data.
- The model may not reflect current real estate market conditions.
- The project is trained on California data and may not generalize to other geographical regions.
- Feature importance and what-if analysis describe model behaviour, not causal relationships.
- The application depends on the saved trained model and compatible Python dependencies.

## 🔮 Future Improvements

- Integrate more recent housing datasets.
- Improve prediction accuracy through hyperparameter tuning.
- Add more geographical and economic features.
- Develop a dedicated Android application.
- Explore additional Machine Learning algorithms.

## 🎓 Internship Project

**Project:** PriceWise – House Price Prediction App  
**Domain:** Machine Learning  
**Internship:** Remote Machine Learning Internship at SkillMe

This project helped me gain practical experience in data preprocessing, feature engineering, regression modelling, model evaluation, visualization and deploying a Machine Learning application using Streamlit.

## 👨‍💻 Author

**Sahil Sutar**

B.Tech – Electronics and Telecommunication Engineering

GitHub: https://github.com/UkAnonymous

---

⭐ If you find this project interesting, feel free to explore the repository and try the live application!
