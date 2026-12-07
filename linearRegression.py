#singlelinear regression

import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Step1 : Load the dataset
st.title("Single Linear Regression")
st.header("Step 1: Load and Display data")
uploaded_file = st.file_uploader("Upload a CSV file", type="csv")

if uploaded_file is not None:
    dataset = pd.read_csv(uploaded_file)
    st.dataframe(dataset)

# Step 2: Visualize the data
st.header("Step 2: Days Before Check-in vs Room Price")
fig, ax = plt.subplots()
ax.scatter(dataset['Days_Before_Checkin'], dataset['Room_Price_INR'], color='red')
ax.set_xlabel("Days Before Check-in")
ax.set_ylabel("Room Price (INR)")
st.pyplot(fig)

#train the model
st.header("Step 3: Train the Linear Regression Model")
X = dataset[['Days_Before_Checkin']]
Y = dataset['Room_Price_INR']

#Step 4: Split the dataset into training and testing sets
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=0)

#Step 5: Create and train the Linear Regression model
regressor = LinearRegression()
regressor = regressor.fit(X_train, Y_train)
st.success("Model trained successfully!")

#Step 6:  Visualize the regression line
st.header("Step 4: Visualize the Regression Line")
fig, ax2 = plt.subplots()
ax2.scatter(X,Y, color='red', label='Actual Data')
ax2.plot(X_train, regressor.predict(X_train), color='blue', label='Regression Line')
ax2.set_xlabel("Days Before Check-in")
ax2.set_ylabel("Room Price (INR)")
ax2.legend()
st.pyplot(fig)

#Step 7: Make predictions
st.header("Step 5: Make Predictions")
days_before_checkin = st.number_input("Enter the number of days before check-in to predict the room price:", min_value=0, step=1)
if st.button("Predict"):
    predicted_price = regressor.predict([[days_before_checkin]])
    st.write(f"The predicted room price for {days_before_checkin} days before check-in is: INR {predicted_price[0]:.2f}")