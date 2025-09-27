import pandas as pd
import seaborn as sns
  
  #write a fumction to load the data
def load_data():
    """Load the dataset and return a pandas  dataFrame."""
    df = sns.load_dataset("tips")
    return df
