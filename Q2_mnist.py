# /*********************************************************************************
# * Assignment 2
# * Name: Ved Snehalkumar Patel
# * Student ID: 165627225
# * Date: 27-11-2025
# * Course: CSV 620 NSB
# *********************************************************************************/
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from keras.utils import to_categorical
from keras import layers, Sequential
import matplotlib.pyplot as plt

train_df = pd.read_csv(os.path.join("Q2","mnist_train.csv"), header=None)
test_df = pd.read_csv(os.path.join("Q2","mnist_test.csv"), header=None)

y_train_raw = train_df.iloc[:,0].values
X_train_raw = train_df.iloc[:,1:].values
y_test_raw = test_df.iloc[:,0].values
X_test_raw = test_df.iloc[:,1:].values

X_train_raw = X_train_raw.astype("float32")/255.0
X_test_raw = X_test_raw.astype("float32")/255.0

X_train_raw = X_train_raw.reshape(-1,28,28,1)
X_test_raw = X_test_raw.reshape(-1,28,28,1)

X_train, X_val, y_train_text, y_val_text = train_test_split(
    X_train_raw, y_train_raw, test_size=0.2, random_state=42
)

le = LabelEncoder()
y_train = le.fit_transform(y_train_text)
y_val = le.transform(y_val_text)
y_test = le.transform(y_test_raw)

y_train = to_categorical(y_train)
y_val = to_categorical(y_val)
y_test = to_categorical(y_test)

nn = Sequential([
    layers.Conv2D(8,(3,3),activation='relu',input_shape=(28,28,1)),
    layers.MaxPool2D((2,2)),
    layers.Conv2D(16,(3,3),activation='relu'),
    layers.MaxPool2D((2,2)),
    layers.Flatten(),
    layers.Dense(32,activation='relu'),
    layers.Dense(10,activation='softmax')
])

nn.compile(optimizer='adam',loss='categorical_crossentropy',metrics=['accuracy'])

H = nn.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=10)

plt.plot(H.history['accuracy'], label='train accuracy')
plt.plot(H.history['val_accuracy'], label='val accuracy')
plt.plot(H.history['loss'], label='loss')
plt.plot(H.history['val_loss'], label='val loss')
plt.legend()
plt.show()

loss, acc = nn.evaluate(X_test_raw, y_test)
print("Test accuracy:", acc)

nn.save("mnist_cnn.h5")
