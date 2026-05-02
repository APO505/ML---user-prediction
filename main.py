import kagglehub
import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np 
from sklearn.model_selection import learning_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# Download data and you can change the path according to your data and path or source 
path = kagglehub.dataset_download("thedevastator/online-shopping-consumer-behavior-dataset")

print("Path to dataset files:", path)
 #show all folder that exist 
print(os.listdir(path))
csv_file = os.path.join(path, 'Social_Network_Ads.csv')
df = pd.read_csv(csv_file)

print(df.head())
print(df.tail())

print("type :", df.shape)


print(df['Purchased'].value_counts())

#show the informtion 
print(df.info())

#show the missing info 
print(df.isnull().sum())

sns.countplot(x='Purchased', data=df)
plt.show()
sns.boxplot(x='Purchased', y='Age', data=df)
plt.show()

X = df[['Age', 'EstimatedSalary']]
y = df['Purchased']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, train_size=0.8, random_state=50)


scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LogisticRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test) 

print("Accuracy:", accuracy_score(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

train_accuracy = model.score(X_train, y_train)
test_accuracy = model.score(X_test, y_test)

print(f"Train Accuracy: {train_accuracy:.4f}")
print(f"Test Accuracy:  {test_accuracy:.4f}")
print(f"Difference:     {abs(train_accuracy - test_accuracy):.4f}")


train_sizes, train_scores, test_scores = learning_curve(
    model, X, y,
    cv=5,
    train_sizes=np.linspace(0.1, 1.0, 10),
    scoring='accuracy'
)


train_mean = train_scores.mean(axis=1)
test_mean  = test_scores.mean(axis=1)


plt.figure(figsize=(8, 5))
plt.plot(train_sizes, train_mean, label='Train Accuracy', color='blue')
plt.plot(train_sizes, test_mean,  label='Test Accuracy',  color='orange')
plt.xlabel('Training Data Size')
plt.ylabel('Accuracy')
plt.title('Learning Curve')
plt.legend()
plt.grid(True)
plt.show()
