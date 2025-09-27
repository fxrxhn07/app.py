# the purpose of this file is to load the data from load_data.py and load the trained model from trian_model.py and save it to a file

import joblib
from data.load_data import load_data
from model.train_model import train_model

def train_and_save_model():
    """Load data, train the model, and save it to a file."""
    #load the data
    df = load_data() #this function provide the dataframe
    
    #train the model
    model = train_model(df) # this function porvuides the trained model
    
    #save the trained model to a file
    joblib.dump(model, "random_forest_model.pkl")
    print("model saved to random_forest_model.pkl")

if __name__ == "__main__":
    train_and_save_model()
