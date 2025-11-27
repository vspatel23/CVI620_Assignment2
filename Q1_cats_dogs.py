# /*********************************************************************************
# * Assignment 2
# * Name: Ved Snehalkumar Patel
# * Student ID: 165627225
# * Date: 27-11-2025
# * Course: CSV 620 NSB
# *********************************************************************************/
import os
import glob
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from keras.utils import to_categorical
from keras import layers, Sequential
import matplotlib.pyplot as plt

data_list = []
label_list = []

pattern = os.path.join("Q1", "train", "*", "*")

for i, address in enumerate(glob.glob(pattern)):
    image = cv2.imread(address)
    if image is None:
        continue
    image = cv2.resize(image, (32,32))
    image = image/255.0
    data_list.append(image)
    label_list.append(address.split(os.sep)[-2])
    if i % 200 == 0:
        print(i, "images processed")

X = np.array(data_list)
y = np.array(label_list)

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2)

le = LabelEncoder()
y_train = le.fit_transform(y_train)
y_val = le.transform(y_val)

y_train = to_categorical(y_train)
y_val = to_categorical(y_val)

nn = Sequential([
    layers.Conv2D(8,(3,3),activation='relu',input_shape=(32,32,3)),
    layers.MaxPool2D((2,2)),
    layers.Conv2D(16,(3,3),activation='relu'),
    layers.MaxPool2D((2,2)),
    layers.Flatten(),
    layers.Dense(10,activation='relu'),
    layers.Dense(8,activation='relu'),
    layers.Dense(y_train.shape[1],activation='softmax')
])

nn.compile(optimizer='adam',loss='categorical_crossentropy',metrics=['accuracy'])

H = nn.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=10)

plt.plot(H.history['accuracy'], label='train accuracy')
plt.plot(H.history['val_accuracy'], label='val accuracy')
plt.plot(H.history['loss'], label='loss')
plt.plot(H.history['val_loss'], label='val loss')
plt.legend()
plt.show()

test_data = []
test_labels = []
test_pattern = os.path.join("Q1","test","*","*")

for address in glob.glob(test_pattern):
    image = cv2.imread(address)
    if image is None:
        continue
    image = cv2.resize(image,(32,32))
    image = image/255.0
    test_data.append(image)
    test_labels.append(address.split(os.sep)[-2])

if len(test_data) > 0:
    X_test = np.array(test_data)
    y_test = le.transform(np.array(test_labels))
    y_test = to_categorical(y_test)
    loss, acc = nn.evaluate(X_test, y_test)
    print("Test accuracy:", acc)

nn.save("cats_dogs_cnn.h5")
