import  pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib #for saving the model

def  train_model(df):
    """Train a machine learning model on the provided DataFrame."""
    
    #separate tips and rest of the variables as x and y
    X = df.drop("tip",axis=1)
    y = df["tip"]
    
    #identify categorical and numerical columns
    categorical_cols = X.select_dtypes(include=["category"]).columns
    numerical_cols = X.select_dtypes(exclude=["category"]).columns
    
    #One hot encoidng for categorical variable
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numerical_cols),
            ("cat", OneHotEncoder(), categorical_cols),
        ]
    )
    
    #create a pipeline that first transfroms the dta then fits the model
    model = Pipeline(
        steps=[
            ("preprocessor",preprocessor),
            ("regressor", RandomForestRegressor(n_estimators=100, random_state=0)),
        ]
    )
    
    #split the data into training adn testing sets
    X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2 ,random_state=42)
    
    # fit the model
    model.fit(X_train, y_train)
    
    return model