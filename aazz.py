import joblib
model = joblib.load('models/titanic_model.pkl')
print(model.feature_names_in_)