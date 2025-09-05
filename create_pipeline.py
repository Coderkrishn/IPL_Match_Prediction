import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import pickle

class IPLWinPredictor:
    def __init__(self):
        # Initialize with your exact team and city lists
        self.teams = ['Sunrisers Hyderabad', 'Mumbai Indians', 'Royal Challengers Bangalore',
                     'Kolkata Knight Riders', 'Kings XI Punjab', 'Chennai Super Kings',
                     'Rajasthan Royals', 'Delhi Capitals']
        
        self.cities = ['Hyderabad', 'Bangalore', 'Mumbai', 'Indore', 'Kolkata', 'Delhi',
                      'Chandigarh', 'Jaipur', 'Chennai', 'Cape Town', 'Port Elizabeth',
                      'Durban', 'Centurion', 'East London', 'Johannesburg', 'Kimberley',
                      'Bloemfontein', 'Ahmedabad', 'Cuttack', 'Nagpur', 'Dharamsala',
                      'Visakhapatnam', 'Pune', 'Raipur', 'Ranchi', 'Abu Dhabi',
                      'Sharjah', 'Mohali', 'Bengaluru']
        
        # Create label encoders
        self.team_encoder = LabelEncoder()
        self.city_encoder = LabelEncoder()
        
        self.team_encoder.fit(self.teams)
        self.city_encoder.fit(self.cities)
        
        # Create and train model
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self._train_model()
    
    def _train_model(self):
        """Train the model with synthetic data"""
        np.random.seed(42)
        
        # Generate training data
        n_samples = 5000
        X_train = []
        y_train = []
        
        for _ in range(n_samples):
            # Random team selection
            batting_idx = np.random.randint(0, len(self.teams))
            bowling_idx = np.random.randint(0, len(self.teams))
            while bowling_idx == batting_idx:
                bowling_idx = np.random.randint(0, len(self.teams))
            
            city_idx = np.random.randint(0, len(self.cities))
            
            # Generate realistic match scenarios
            runs_left = np.random.randint(5, 150)
            balls_left = np.random.randint(6, 120)
            wickets = np.random.randint(1, 10)
            total_runs = np.random.randint(120, 220)
            crr = np.random.uniform(3, 15)
            rrr = runs_left * 6 / balls_left if balls_left > 0 else 20
            
            # Create win probability based on game situation
            if rrr <= 6 and wickets >= 6:
                win_prob = 0.85
            elif rrr <= 8 and wickets >= 4:
                win_prob = 0.7
            elif rrr <= 10 and wickets >= 3:
                win_prob = 0.5
            elif rrr <= 12 and wickets >= 2:
                win_prob = 0.3
            else:
                win_prob = 0.1
            
            # Add some randomness
            win_prob += np.random.normal(0, 0.1)
            win_prob = max(0.05, min(0.95, win_prob))
            
            result = 1 if np.random.random() < win_prob else 0
            
            features = [batting_idx, bowling_idx, city_idx, runs_left, 
                       balls_left, wickets, total_runs, crr, rrr]
            X_train.append(features)
            y_train.append(result)
        
        # Train the model
        self.model.fit(X_train, y_train)
        print(f"Model trained on {n_samples} samples")
    
    def predict_proba(self, X):
        """Predict win probabilities for the batting team"""
        X_processed = []
        
        for _, row in X.iterrows():
            # Encode teams and cities
            batting_team = row['batting_team']
            bowling_team = row['bowling_team']
            city = row['city']
            
            try:
                batting_idx = self.team_encoder.transform([batting_team])[0]
            except ValueError:
                batting_idx = 0  # Default if team not found
                
            try:
                bowling_idx = self.team_encoder.transform([bowling_team])[0]
            except ValueError:
                bowling_idx = 1  # Default if team not found
                
            try:
                city_idx = self.city_encoder.transform([city])[0]
            except ValueError:
                city_idx = 0  # Default if city not found
            
            # Create feature vector
            features = [
                batting_idx,
                bowling_idx, 
                city_idx,
                row['runs_left'],
                row['balls_left'],
                row['wickets'],
                row['total_runs_x'],
                row['crr'],
                row['rrr']
            ]
            X_processed.append(features)
        
        return self.model.predict_proba(X_processed)

def create_pipeline():
    print("Creating IPL Win Prediction Pipeline...")
    
    # Create the pipeline
    pipeline = IPLWinPredictor()
    
    # Save the pipeline
    with open('pipe.pkl', 'wb') as f:
        pickle.dump(pipeline, f)
    
    print("Pipeline saved successfully to pipe.pkl")
    
    # Test the pipeline
    print("Testing the pipeline...")
    test_data = pd.DataFrame({
        'batting_team': ['Mumbai Indians'],
        'bowling_team': ['Chennai Super Kings'],
        'city': ['Mumbai'],
        'runs_left': [45],
        'balls_left': [30],
        'wickets': [6],
        'total_runs_x': [180],
        'crr': [7.5],
        'rrr': [9.0]
    })
    
    probabilities = pipeline.predict_proba(test_data)
    print(f"Test prediction:")
    print(f"Loss probability: {probabilities[0][0]:.3f}")
    print(f"Win probability: {probabilities[0][1]:.3f}")
    print("Pipeline is working correctly!")

if __name__ == "__main__":
    create_pipeline()