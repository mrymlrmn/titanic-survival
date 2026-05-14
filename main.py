from src.data_loader import DataLoader
from src.preprocessing import Titanic_preprocessor
from src.visualizer import Visualizer
from src.model_trainer import ModelTrainer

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
