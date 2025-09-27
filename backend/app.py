from flask import Flask, request, jsonify
#flask is to create an api end point
# request is to get the dta from streamlit app
# jsonify is to convert the data into json format and return it to the streamlit app
import joblib
import pandas as pd
app = Flask(__name__) #creatiung an object of the flask class

#load the trained model
model = joblib.load("random_forest_model.pkl")

@app.route("/predict", methods=["POST"])
def predict():
    """API endpoint to get predictions from the trained model"""
    data = request.json # get data from request {"total_bill": 16.99, "sex":"male...."}
    
    input_df = pd.DataFrame([{"total_bill":data["total_bill"],
                              "sex":data["sex"],
                              "smoker":data["day"],
                              "time":data["time"],
                              "size":data["size"]}])  #convert dtat to dataframe
    prediction = model.predict(input.df)  #make predictoin # array[tip_value]
    return jsonify({"prediction": prediction[0]})  #return prediction as JSON

if __name__ == "__main__":
    app.run(debug=True) #run the flask app