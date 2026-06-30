import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

#csv file read
data = pd.read_csv("student-mat.csv", encoding="latin1")
print(data.head())

#input & output
X = data[['G1','G2','studytime','failures','absences']]
y = data['G3']

#train test split
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

#model
model = LinearRegression()
model.fit(X_train,y_train)

#prediction
predictions = model.predict(X_test)

#error
error = mean_absolute_error(y_test,predictions)
print("Mean Absolute Error:",error)

#streamlit dashboard
st.title("student Grades Prediction Dashboard")
st.write("Mean Absolute Error of the model:",round(error, 2))

#show dataframe
st.subheader("Test Data")
st.dataframe(pd.concat([X_test,y_test.reset_index(drop=True)],axis=1))

#show graph
st.subheader("Actual vs Predicted Grades")
fig, ax = plt.subplots()
ax.scatter(y_test, predictions)
ax.set_xlabel("Actual Grades")
ax.set_ylabel("Predicted Grades")
ax.set_title("Actual vs Predicted Student Grades")
st.pyplot(fig)

#Interactive Prediction
st.subheader("Predict Grade for a New Student")

# Input sliders
g1 = st.slider("Previous Grade G1", 0, 20, 10)
g2 = st.slider("Previous Grade G2", 0, 20, 10)
studytime = st.slider("Weekly Study Time (1-4)", 1, 4, 2)
failures = st.slider("Number of Past Failures", 0, 4, 0)
absences = st.slider("Number of Absences", 0, 30, 0)

# Prediction button
if st.button("Predict Final Grade (G3)"):
    new_data = pd.DataFrame([[g1, g2, studytime, failures, absences]],
                            columns=['G1', 'G2', 'studytime', 'failures', 'absences'])
    pred = model.predict(new_data)[0]
    st.success(f"Predicted Final Grade (G3): {round(pred, 2)}")
