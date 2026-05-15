from src.data_loader import DataLoader
from src.preprocessing import Titanic_preprocessor
from src.visualizer import Visualizer
from src.model_trainer import ModelTrainer
import pandas as pd


# Load data
loader = DataLoader("data/Titanic-Dataset.csv")
df = loader.load()

# Preprocess data
preprocessor = Titanic_preprocessor(df)
df = preprocessor.process()

# Visualize data
viz = Visualizer(df)
viz.full_report()

# Train and evaluate model
trainer = ModelTrainer(df)
trainer.run()



# Load test data
test_loader = DataLoader("data/tested.csv")
df_test = test_loader.load()

# Preprocess test data
test_preprocessor = Titanic_preprocessor(df_test)
df_test = test_preprocessor.process()

# Predict
import joblib
model = joblib.load('models/titanic_model.pkl')
X_test = df_test.drop(columns=['Survived', 'PassengerId'])
predictions = model.predict(X_test)

# Save submission file
submission = pd.DataFrame({
    'PassengerId': df_test['PassengerId'],
    'Survived': predictions
})
submission.to_csv('submission.csv', index=False)
print("Submission file created!")