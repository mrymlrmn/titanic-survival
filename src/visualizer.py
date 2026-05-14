import matplotlib.pyplot as plt
import seaborn as sns

class Visualizer:
    def __init__(self, df):
        # Store the dataframe
        self.df = df

    def full_report(self):
        # Create a 2x2 grid of charts
        fig, axes = plt.subplots(2, 2, figsize=(20, 10))
        fig.suptitle('Exploratory Data Analysis (EDA)', fontsize=16)

        # Chart 1: Survival rate by gender
        self.df.groupby('Sex')['Survived'].mean().plot(kind='bar', ax=axes[0, 0], color='steelblue')
        axes[0, 0].set_title('Survival Rate by Gender')
        axes[0, 0].set_xticklabels(['Male', 'Female'], rotation=0)

        # Chart 2: Survival rate by ticket class
        self.df.groupby('Pclass')['Survived'].mean().plot(kind='bar', ax=axes[0, 1], color='salmon')
        axes[0, 1].set_title('Survival Rate by Ticket Class')

        # Chart 3: Age distribution by survival
        self.df[self.df['Survived'] == 1]['Age'].hist(ax=axes[1, 0], color='green', alpha=0.7, label='Survived')
        self.df[self.df['Survived'] == 0]['Age'].hist(ax=axes[1, 0], color='red', alpha=0.7, label='Did not survive')
        axes[1, 0].set_title('Age Distribution by Survival')
        axes[1, 0].legend()

        # Chart 4: Survival rate by family size
        self.df['Family'] = self.df['SibSp'] + self.df['Parch']
        self.df.groupby('Family')['Survived'].mean().plot(kind='bar', ax=axes[1, 1], color='purple')
        axes[1, 1].set_title('Survival Rate by Family Size')

        plt.tight_layout()
        plt.show()
        fig.savefig('charts/eda_report.png')