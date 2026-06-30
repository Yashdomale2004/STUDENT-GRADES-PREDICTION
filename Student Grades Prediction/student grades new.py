import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

#csv file read
data = pd.read_csv(r"C:\Users\SANZAL\OneDrive\Desktop\Student Grades Prediction\student-mat.csv",encoding="latin1")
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

#show graph
import matplotlib.pyplot as plt

# Actual vs Predicted values
plt.figure()
plt.scatter(y_test, predictions)
# diagonal line
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         linestyle='--')
plt.xlabel("Actual Grades")
plt.ylabel("Predicted Grades")
plt.title("Actual vs Predicted Student Grades")
plt.text(2, 18, "AI Insight:\nHigher predicted grades\nindicate better performance",
         fontsize=9)
plt.show()

for actual, pred in zip(y_test[:5], predictions[:5]):
    if pred < 10:
        remark = "At Risk – Needs Improvement"
    elif pred < 14:
        remark = "Average Performance"
    else:
        remark = "Good Performance"
    
    print(f"Actual: {actual}, Predicted: {round(pred,2)} → AI Remark: {remark}")
    
at_risk = predictions < 8
print("AI Detected At-Risk Students:", at_risk.sum())

def ai_recommendation(pred):
    if pred < 10:
        return "AI Recommendation: Study hours badhao, extra classes lo"
    elif pred < 14:
        return "AI Recommendation: Regular practice aur revision karo"
    else:
        return "AI Recommendation: Excellent, consistency maintain rakho"

for actual, pred in zip(y_test[:5], predictions[:5]):
    print(f"Actual: {actual}, Predicted: {round(pred,2)}")
    print(ai_recommendation(pred))
    print("-" * 40)
    