import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

DATA_PATH=r"D:\mlproject6\data\train\train.csv"
def process():
    num_attributes=['fico', 'int.rate', 'installment', 'log.annual.inc', 
                      'dti', 'revol.bal', 'revol.util', 'inq.last.6mths', 
                      'delinq.2yrs', 'pub.rec', 'days.with.cr.line']
    cat_attributes=['purpose']
    data=pd.read_csv(DATA_PATH)
    num_pipelines=Pipeline(
        steps=[('scaler',StandardScaler())]
    )
    cat_pipelines=Pipeline(
        steps=[(
            'encoder',OneHotEncoder(handle_unknown='ignore')
        )]
    )

    preprocessor=ColumnTransformer(
        [
            ('num_pipeline',num_pipelines,num_attributes),
            ('cat_pipeline',cat_pipelines,cat_attributes)
        ]
    )
    X=data.drop("not.fully.paid",axis=1)
    y=data["not.fully.paid"]
    x_processed,y=split(X,y,preprocessor)
    return x_processed,y

def split(X,y,preprocessor):
    X_processed=preprocessor.fit_transform(X)
    joblib.dump(preprocessor,"MODELS\preprocessor.joblib")
    return X_processed,y

if __name__=="__main__":
    x,y=process()