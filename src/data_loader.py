import pandas as pd

class DataLoader:
    def __init__(self, path):
        # Store the file path
        self.path = path

    def load(self):
        # Load the CSV file into a dataframe
        df = pd.read_csv(self.path)
        print(f"Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
        return df