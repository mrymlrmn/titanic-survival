from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib

class ModelTrainer:
    def __init__(self, df):
        self.df = df
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)

    def prepare_data(self):
        # Separate features and target
        X = self.df.drop(columns=['Survived', 'PassengerId'])
        y = self.df['Survived']
        
        # Split data into training and testing sets
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

    def train(self):
        # Train the model
        self.model.fit(self.X_train, self.y_train)

    def evaluate(self):
        # Evaluate the model
        y_pred = self.model.predict(self.X_test)
        print(f"Accuracy: {accuracy_score(self.y_test, y_pred):.2f}")
        print(classification_report(self.y_test, y_pred))

    def save_model(self):
        # Save the model to disk
        joblib.dump(self.model, 'models/titanic_model.pkl')
        print("Model saved successfully")

    def run(self):
        self.prepare_data()
        self.train()
        self.evaluate()
        self.save_model()