import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Step 1: Load the dataset
st.title("Polynomial Regression")
st.header("Step 1: Load and Display Data")

uploaded_file = st.file_uploader("Upload Studentrecords CSV file", type="csv")

if uploaded_file is not None:

    dataset = pd.read_csv(uploaded_file)

    st.dataframe(dataset)

    # Step 2: Visualize the data
    st.header("Step 2: Hours vs Scores")

    X = dataset[['Hours']]
    Y = dataset['Scores']

    fig, ax = plt.subplots()
    ax.scatter(X, Y, color='red', label='Actual Data')
    ax.set_xlabel("Hours")
    ax.set_ylabel("Scores")
    ax.legend()
    st.pyplot(fig)

    # Step 3: Convert data into Polynomial Features
    st.header("Step 3: Polynomial Feature Transformation")

    degree = st.slider("Select Polynomial Degree", 2, 5, 2)

    poly = PolynomialFeatures(degree=degree)

    X_poly = poly.fit_transform(X)

    st.write("Polynomial features created successfully!")

    # Step 4: Split the dataset
    st.header("Step 4: Split Training and Testing Data")

    X_train, X_test, Y_train, Y_test = train_test_split(
        X_poly, Y, test_size=0.2, random_state=0
    )

    # Step 5: Train the Polynomial Regression Model
    st.header("Step 5: Train the Model")

    regressor = LinearRegression()
    regressor.fit(X_train, Y_train)

    st.success("Polynomial Regression Model trained successfully!")

    # Step 6: Visualize the Regression Curve
    st.header("Step 6: Visualize the Polynomial Regression Curve")

    X_curve = np.linspace(
        X['Hours'].min(), X['Hours'].max(), 100
    ).reshape(-1, 1)

    X_curve_poly = poly.transform(X_curve)

    Y_curve = regressor.predict(X_curve_poly)

    fig, ax = plt.subplots()

    ax.scatter(X, Y, color='red', label='Actual Data')
    ax.plot(X_curve, Y_curve, color='blue', label='Polynomial Regression Curve')

    ax.set_xlabel("Hours")
    ax.set_ylabel("Scores")
    ax.legend()

    st.pyplot(fig)

    # Step 7: Make Predictions
    st.header("Step 7: Make Predictions")

    hours = st.number_input(
        "Enter the number of study hours to predict the score:",
        min_value=0.0,
        step=0.5
    )

    if st.button("Predict"):
        input_data = poly.transform(np.array([[hours]]))

        predicted_scores = regressor.predict(input_data)

        st.success(
            f"The predicted score for {hours} study hours is: {predicted_scores[0]:.2f}"
        )