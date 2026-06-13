import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from keras.models import Sequential
from keras.layers import Dense

df = pd.read_csv("Petrol Consumption.csv")
print(df.head())

if 'Petrol_Consumption' not in df.columns:
    raise ValueError("Dataset must include the 'Petrol_Consumption' column.")

# split into input (X) and output (Y) variables
y = df.pop('Petrol_Consumption')
X = df

print(f"\nFeatures ({X.shape[1]}): {list(X.columns)}")
print("Target: AboveMedianPrice")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

model = Sequential()
model.add(Dense(10, input_dim=X.shape[1], kernel_initializer='normal', activation='relu'))
model.add(Dense(6, kernel_initializer='normal', activation='relu'))
model.add(Dense(1, kernel_initializer='normal'))
model.compile(loss='mean_squared_error', optimizer='adam')

model_history = model.fit(X_train, y_train, batch_size=10, epochs=100, verbose=1)

print("\nModel summary:")
model.summary()

Y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, Y_pred)
print(f"\nMean Absolute Error: {mae:.4f}")
print("Sample predictions:")
print(pd.DataFrame({'Actual': y_test.reset_index(drop=True), 'Predicted': Y_pred.flatten()}).head())
