import streamlit as st
import joblib
import pandas as pd

# Load Model
model = joblib.load('models/titanic_model.pkl')

st.title("Titanic Survival Prediction")
st.write("Enter the passenger information to predict their survival.")

# Input Fields
pclass = st.selectbox("Ticket Class", [1, 2, 3], help="1 = First, 2 = Second, 3 = Third")
sex = st.selectbox("Sex", ["female", "male"])
age = st.slider("Age", 0, 80, 25)
sibsp = st.slider("Number of Siblings/Spouses Aboard", 0, 8, 0)
parch = st.slider("Number of Parents/Children Aboard", 0, 6, 0)
fare = st.number_input("Fare Paid (£)", min_value=0.0, value=32.0)
embarked = st.selectbox("Port of Embarkation", ["Cherbourg", "Queenstown", "Southampton"])

# Encode Features to match your exact list
sex_val = 1 if sex == "male" else 0

# One-Hot Encoding for Embarked columns
embarked_c = 1 if embarked == "Cherbourg" else 0
embarked_q = 1 if embarked == "Queenstown" else 0
embarked_s = 1 if embarked == "Southampton" else 0

# Feature Engineering for Family column
family_val = sibsp + parch + 1

# Predict button
if st.button("Predict Survival"):
    # The columns are ordered exactly like your model.feature_names_in_ list
    input_data = pd.DataFrame(
        [[pclass, sex_val, age, sibsp, parch, fare, embarked_c, embarked_q, embarked_s, family_val]],
        columns=['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked_C', 'Embarked_Q', 'Embarked_S', 'Family']
    )
    
    prediction = model.predict(input_data)
    
    if prediction[0] == 1:
        st.success("The passenger would have SURVIVED!")
    else:
        st.error("The passenger would NOT have survived.")