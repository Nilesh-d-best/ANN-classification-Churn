import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.preprocessing import StandardScaler,LabelEncoder,OneHotEncoder
import pandas as pd
import pickle

try:
    model = load_model('model.h5')
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

with open('label_encoder_gender.pkl','rb') as file:
    label_encoder_gender = pickle.load(file)

with open('onehot_encoder_geo.pkl','rb') as file:
    onehot_encoder_geo = pickle.load(file)

with open('scaler.pkl','rb') as file:
    scaler = pickle.load(file)

## streamlit app

st.title("Customer Churn Prediction")

st.write("App Loaded Successfully")

geography = st.selectbox('Geography',onehot_encoder_geo.categories_[0])
gender = st.selectbox('Gender',label_encoder_gender.classes_)
age = st.slider('Age',18,92,value=45)
balance = st.number_input('Balance',value=45000)
credit_score = st.number_input('Credit Score',value=450)
estimated_salary = st.number_input('Estimated Salary',value=45000)
tenure = st.slider('Tenure',0,10,value=4)
num_of_products = st.slider('Number of products',1,4,value=2)
has_cr_card = st.selectbox('Has Credit Card(1 is Yes,0 is No)',[0,1])
is_active_customer = st.selectbox('Is Active Member(1 is Yes,0 is No)',[0,1])

input_data = pd.DataFrame({
    'CreditScore':[credit_score],
    'Gender':[label_encoder_gender.transform([gender])[0]],
    'Age':[age],
    'Tenure':[tenure],
    'Balance':[balance],
    'NumOfProducts':[num_of_products],
    'HasCrCard':[has_cr_card],
    'IsActiveMember':[is_active_customer],
    'EstimatedSalary':[estimated_salary]
})

geo_encoded =onehot_encoder_geo.transform([[geography]]).toarray()
geo_encoded_df = pd.DataFrame(geo_encoded,columns=onehot_encoder_geo.get_feature_names_out(['Geography']))


## Combine one-hot encoded columns with input data
input_data = pd.concat([input_data.reset_index(drop = True),geo_encoded_df],axis=1)

input_scaled = scaler.transform(input_data)
prediction = model.predict(input_scaled)
prediction_proba = prediction[0][0]

st.write(f'Churn Probability{prediction_proba}')

if prediction[0][0] > 0.5:
    st.write('Customer likely to churn')
else:
    st.write('Customer not likely to churn')