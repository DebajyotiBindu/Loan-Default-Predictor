import tensorflow as tf
import pandas as pd
import joblib
import sys
import os
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense,Dropout
from sklearn.utils import class_weight
import numpy as np

root_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if root_path not in sys.path:
    sys.path.append(root_path)

from src.processor.processing import process
from sklearn.metrics import classification_report,confusion_matrix

VAL_PATH=r"D:\mlproject6\data\val\val.csv"
TEST_PATH=r"D:\mlproject6\data\test\test.csv"
PREPROCESSOR_PATH=r"D:\mlproject6\MODELS\preprocessor.joblib"
def create_model(input_dim):
    model=Sequential(
        [
            Dense(128,activation='relu',input_shape=(input_dim,)),
            Dropout(0.2),
            Dense(64,activation='relu'),
            Dropout(0.2),
            Dense(32,activation='relu'),
            Dropout(0.2),
            Dense(1,activation='sigmoid')
        ]
    )
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy','AUC','Precision','Recall']
    )
    return model

def train_model():
    X,y=process()
    val_data=pd.read_csv(VAL_PATH)
    preprocessor=joblib.load(PREPROCESSOR_PATH)
    val_x=preprocessor.transform(val_data.drop(columns=['not.fully.paid']))
    val_y=val_data['not.fully.paid']
    test_data=pd.read_csv(TEST_PATH)
    test_x=preprocessor.transform(test_data.drop(columns=['not.fully.paid']))
    test_y=test_data['not.fully.paid']
    model=create_model(X.shape[1])

    weights=class_weight.compute_class_weight(class_weight='balanced',classes=np.unique(y),y=y)
    dict_weights={0:1.0,1:2.5}
    model.fit(X,y,epochs=30,batch_size=32,validation_data=(val_x,val_y),class_weight=dict_weights)
    model.evaluate(test_x,test_y)
    y_predict=model.predict(test_x)
    y_predict=(y_predict>0.5).astype(int)
    print(classification_report(test_y,y_predict))
    print(confusion_matrix(test_y,y_predict))
    model.save("MODELS\loan_model.h5")

if __name__=="__main__":
    train_model()
