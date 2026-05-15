import pandas as pd

class Titanic_preprocessor:
    def __init__(self, df):
        # Store the dataframe
        self.df = df

    def drop_columns(self):
        # Remove irrelevant columns
        self.df.drop(columns=['Name', 'Ticket', 'Cabin'], inplace=True)
        return self.df

    def fill_missing(self):
        # Fill missing values with median
        self.df.fillna({
            'Age': self.df['Age'].median(),
            'Fare': self.df['Fare'].median()
        }, inplace=True)
        return self.df

    def encode(self):
        # Convert gender to numeric: female=1, male=0
        self.df['Sex'] = self.df['Sex'].map({
            'female': 1,
            'male': 0
        })
        # Convert port of embarkation to separate binary columns
        self.df = pd.get_dummies(self.df, columns=['Embarked'])
        # Create family size column
        self.df['Family'] = self.df['SibSp'] + self.df['Parch']
        return self.df

    def process(self):
        # Run all preprocessing steps in order
        self.drop_columns()
        self.fill_missing()
        self.encode()
        return self.df