import os
import pandas as pd

DATA_PATH=r"D:\mlproject6\data\loan_data.csv"
def load_data():
    splits=["train","val","test"]
    if(os.path.exists(DATA_PATH)):
        for split in splits:
            os.makedirs(os.path.join("data",split),exist_ok=True)
        data=pd.read_csv(DATA_PATH)
        train_list=data[:int(0.7*len(data))]
        val_list=data[int(0.7*len(data)):int(0.85*len(data))]
        test_list=data[int(0.85*len(data)):]
        train_list.to_csv(os.path.join("data","train","train.csv"),index=False)
        val_list.to_csv(os.path.join("data","val","val.csv"),index=False)
        test_list.to_csv(os.path.join("data","test","test.csv"),index=False)

if __name__=="__main__":
    load_data()
