import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

# Load dataset
data = pd.read_csv("ipl_data.csv")

# -------------------------------
# FIX 1: Proper Encoding
# -------------------------------
le_team = LabelEncoder()
le_winner = LabelEncoder()

# Get all unique teams
all_teams = list(set(data['team1']) | set(data['team2']))
le_team.fit(all_teams)

# Encode features
data['team1'] = le_team.transform(data['team1'])
data['team2'] = le_team.transform(data['team2'])

# Encode target
data['winner'] = le_winner.fit_transform(data['winner'])

# -------------------------------
# Train Model
# -------------------------------
X = data[['team1', 'team2']]
y = data['winner']

model = DecisionTreeClassifier()
model.fit(X, y)

# Accuracy
print("Model Accuracy:", model.score(X, y))

# -------------------------------
# Prediction Function
# -------------------------------
def predict_winner(team1, team2):
    try:
        t1 = le_team.transform([team1])[0]
        t2 = le_team.transform([team2])[0]

        # FIX 2: Use DataFrame (no warning)
        input_data = pd.DataFrame([[t1, t2]], columns=['team1', 'team2'])

        # Prediction
        result = model.predict(input_data)
        winner = le_winner.inverse_transform(result)[0]

        # Probability
        probs = model.predict_proba(input_data)
        confidence = max(probs[0]) * 100

        return winner, confidence

    except:
        return None, None

# -------------------------------
# User Input
# -------------------------------
team1 = input("Enter Team 1: ").upper()
team2 = input("Enter Team 2: ").upper()

winner, confidence = predict_winner(team1, team2)

if winner:
    print(f"Predicted Winner: {winner} ({confidence:.2f}% confidence)")
else:
    print("Invalid team name! Check dataset.")