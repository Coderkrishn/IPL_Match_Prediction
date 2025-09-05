import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import pickle

def create_simple_pipeline():
    """Create a simple working pipeline for IPL predictions"""
    
    # Define teams and cities exactly as in your Streamlit app
    teams = ['Sunrisers Hyderabad', 'Mumbai Indians', 'Royal Challengers Bangalore',
             'Kolkata Knight Riders', 'Kings XI Punjab', 'Chennai Super Kings',
             'Rajasthan Royals', 'Delhi Capitals']
    
    cities = ['Hyderabad', 'Bangalore', 'Mumbai', 'Indore', 'Kolkata', 'Delhi',
              'Chandigarh', 'Jaipur', 'Chennai', 'Cape Town', 'Port Elizabeth',
              'Durban', 'Centurion', 'East London', 'Johannesburg', 'Kimberley',
              'Bloemfontein', 'Ahmedabad', 'Cuttack', 'Nagpur', 'Dharamsala',
              'Visakhapatnam', 'Pune', 'Raipur', 'Ranchi', 'Abu Dhabi',
              'Sharjah', 'Mohali', 'Bengaluru']
    
    print("Creating label encoders...")
    
    # Create label encoders
    team_encoder = LabelEncoder()
    city_encoder = LabelEncoder()
    team_encoder.fit(teams)
    city_encoder.fit(cities)
    
    print("Generating training data...")
    
    # Generate synthetic training data
    np.random.seed(42)
    n_samples = 2000
    
    X_train = []
    y_train = []
    
    for i in range(n_samples):
        # Select random teams and city
        batting_team = np.random.choice(teams)
        bowling_team = np.random.choice([t for t in teams if t != batting_team])
        city = np.random.choice(cities)
        
        # Encode them
        batting_idx = team_encoder.transform([batting_team])[0]
        bowling_idx = team_encoder.transform([bowling_team])[0]
        city_idx = city_encoder.transform([city])[0]
        
        # Generate match situation
        runs_left = np.random.randint(5, 120)
        balls_left = np.random.randint(6, 120)
        wickets = np.random.randint(1, 10)
        total_runs = np.random.randint(120, 200)
        crr = np.random.uniform(4, 12)
        rrr = runs_left * 6 / balls_left if balls_left > 0 else 20
        
        # Simple win logic
        if rrr <= 6 and wickets >= 6:
            win_prob = 0.8
        elif rrr <= 8 and wickets >= 4:
            win_prob = 0.6
        elif rrr <= 12 and wickets >= 2:
            win_prob = 0.4
        else:
            win_prob = 0.2
        
        result = 1 if np.random.random() < win_prob else 0
        
        X_train.append([batting_idx, bowling_idx, city_idx, runs_left, 
                       balls_left, wickets, total_runs, crr, rrr])
        y_train.append(result)
    
    print("Training model...")
    
    # Train model
    model = RandomForestClassifier(n_estimators=50, random_state=42)
    model.fit(X_train, y_train)
    
    print("Creating pipeline object...")
    
    # Create pipeline dictionary
    pipeline = {
        'model': model,
        'team_encoder': team_encoder,
        'city_encoder': city_encoder,
        'teams': teams,
        'cities': cities
    }
    
    return pipeline

def save_pipeline():
    """Create and save the pipeline"""
    pipeline = create_simple_pipeline()
    
    print("Saving pipeline...")
    with open('pipe.pkl', 'wb') as f:
        pickle.dump(pipeline, f)
    
    print("✅ Pipeline saved successfully!")
    return pipeline

def test_pipeline():
    """Test the saved pipeline"""
    print("Testing saved pipeline...")
    
    # Load the pipeline
    with open('pipe.pkl', 'rb') as f:
        pipe = pickle.load(f)
    
    # Test prediction
    batting_team = 'Mumbai Indians'
    bowling_team = 'Chennai Super Kings'
    city = 'Mumbai'
    
    # Encode inputs
    batting_idx = pipe['team_encoder'].transform([batting_team])[0]
    bowling_idx = pipe['team_encoder'].transform([bowling_team])[0]
    city_idx = pipe['city_encoder'].transform([city])[0]
    
    # Create test features
    test_features = [[batting_idx, bowling_idx, city_idx, 45, 30, 6, 180, 7.5, 9.0]]
    
    # Predict
    probabilities = pipe['model'].predict_proba(test_features)
    
    print(f"Test prediction:")
    print(f"Loss probability: {probabilities[0][0]:.3f}")
    print(f"Win probability: {probabilities[0][1]:.3f}")
    print("✅ Pipeline test successful!")

if __name__ == "__main__":
    # Create and save pipeline
    save_pipeline()
    
    # Test the pipeline
    test_pipeline()