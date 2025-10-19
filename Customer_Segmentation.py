import streamlit as st 
import numpy as np 
import pandas as pd 
import joblib

kmeans=joblib.load("kmeans.pkl")
scaler=joblib.load("scaler.pkl")

st.title("Customer Segmentation App")
st.write("Enter Customer details to predict the segment")

#creating import fields

age=st.number_input("Age",min_value=18,max_value=80,value=35)
income=st.number_input("Income",min_value=0,max_value=200000,value=50000)
total_spending=st.number_input("Total Spending(sum of purchases)",min_value=0,max_value=5000,value=1000)
num_web_purchases=st.number_input("Number of Web Purchases",min_value=0,max_value=100,value=10)
num_store_purchases=st.number_input("Number of store Purchases",min_value=0,max_value=100,value=10)
num_web_visits=st.number_input("Number of Web Visits Per month",min_value=0,max_value=50,value=3)
recency=st.number_input("Days Since Last Purchase",min_value=0,max_value=365,value=30)

input_data=pd.DataFrame({
    "Age" : [age],
    "Income":[income],
    "Total_Spending":[total_spending],
    "NumStorePurchases":[num_store_purchases],
    "NumWebPurchases":[num_web_purchases],
    "NumWebVisitsMonth":[num_web_visits],
    "Recency":[recency]

})

input_scaled=scaler.transform(input_data)

if st.button("Predict Segment"):

    cluster=kmeans.predict(input_data)

    st.success(f"Predicted Segment : Cluster {cluster}")

    st.write("""
            Cluster 0: High spenders, loyal but losing interest—treat as premium customers.\n
            Cluster 1: Price-sensitive online shoppers—offer discounts and deals.\n
            Cluster 2: Inactive online shoppers—bring them back with win-back offers\n
            Cluster 3: Wealthy buyers, prefer store shopping—offer VIP access.\n
            Cluster 4: Balanced shoppers, use both store and online—reward with loyalty programs.\n
            Cluster 5: High-income, little spend so far—target with luxury offers and personalized service.\n
            """)