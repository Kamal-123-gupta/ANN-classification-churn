# Customer Churn Prediction

This project is a web application built with Streamlit that predicts customer churn using a pre-trained Artificial Neural Network (ANN) model.

## Features

-   Predicts customer churn based on user input.
-   Interactive web interface created with Streamlit.
-   Uses a pre-trained TensorFlow/Keras model.
-   All necessary data preprocessing is done in real-time.

## Getting Started

These instructions will get you a copy of the project up and running on your local machine for development and testing purposes.

### Prerequisites

-   Python 3.9+
-   pip

### Installation

1.  **Clone the repository**
    ```sh
    git clone https://github.com/your-username/customer-churn-prediction.git
    cd customer-churn-prediction
    ```

2.  **Create and activate a virtual environment (recommended)**
    ```sh
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install the required packages**
    ```sh
    pip install -r requirements.txt
    ```

## Usage

To run the application, execute the following command in your terminal:

```sh
streamlit run app.py
```

You can then view the application in your browser at `http://localhost:8501`.

## Files in the Repository

-   `app.py`: The main Python script for the Streamlit application.
-   `model.h5`: The pre-trained Keras model for churn prediction.
-   `scaler.pkl`: The saved `StandardScaler` object for feature scaling.
-   `label_encoder_gender.pkl`: The saved `LabelEncoder` for the 'Gender' feature.
-   `onehot_encoder_geo.pkl`: The saved `OneHotEncoder` for the 'Geography' feature.
-   `Churn_Modelling.csv`: The original dataset used for training the model.
-   `requirements.txt`: A list of all the Python packages required to run the application.
-   `.gitignore`: Specifies which files and directories to ignore in the Git repository.
-   `LICENSE`: The license for the project.

## Model

The model is an Artificial Neural Network (ANN) built with TensorFlow/Keras for binary classification. It takes in customer data (credit score, geography, gender, age, tenure, balance, number of products, credit card status, active member status, and estimated salary) and outputs the probability of that customer churning.
