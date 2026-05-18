# Titanic Survival Prediction

I picked this project because the question felt personal — if you were on the Titanic, would you have made it?

Turns out, a lot depended on things you had no control over: whether you were a woman, how much your ticket cost, whether your family was with you. I wanted to see how well a machine learning model could pick up on those patterns.

**[Try the live app here](https://titanic-survival-refveorjzsjd25tggrgbvj.streamlit.app/)**

## What the data showed

Before training anything, I spent time just looking at the data. A few things stood out:

Gender was by far the strongest signal. The gap between male and female survival rates is striking — the "women and children first" rule wasn't just a saying, it shows up clearly in the numbers.

Ticket class mattered more than I expected. First class passengers had dramatically better survival rates than third class. Money, even in a disaster, made a difference.

Family size had an interesting pattern. Passengers traveling completely alone didn't actually do as well as those with one or two family members. But large families struggled too — probably harder to move quickly together.

![EDA Report](charts/eda_report.png)

## How it went

I built a Random Forest classifier — essentially a collection of decision trees that vote on the outcome. The model ended up at **83% accuracy** on the test set.

| | Precision | Recall | F1-Score |
|---|---|---|---|
| Did not survive | 0.84 | 0.88 | 0.86 |
| Survived | 0.81 | 0.76 | 0.78 |

## Kaggle submission

I submitted the predictions to the Kaggle Titanic competition and scored **0.756** on the public leaderboard.

## Project structure

titanic-survival/
│
├── data/
│   └── Titanic-Dataset.csv
├── src/
│   ├── data_loader.py       # Loads the CSV file
│   ├── preprocessing.py     # Cleans and encodes the data
│   ├── visualizer.py        # EDA charts
│   └── model_trainer.py     # Trains and evaluates the model
├── charts/
│   └── eda_report.png
├── models/
├── main.py
└── requirements.txt


## How to run

## How to run

pip install -r requirements.txt
python main.py
streamlit run app.py

## What I'd try next

Extracting titles from passenger names — Mr, Mrs, Master — might add useful signal the model is currently missing. I'd also like to try XGBoost and see if it pushes the Kaggle score above 0.80.

---

*Dataset from Kaggle — Titanic: Machine Learning from Disaster*

---
**Developed by:** Maryam Larimian — Germany