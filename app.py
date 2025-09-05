import streamlit as st
import pickle
import pandas as pd

teams = ['Sunrisers Hyderabad',
 'Mumbai Indians',
 'Royal Challengers Bangalore',
 'Kolkata Knight Riders',
 'Kings XI Punjab',
 'Chennai Super Kings',
 'Rajasthan Royals',
 'Delhi Capitals']

cities = ['Hyderabad', 'Bangalore', 'Mumbai', 'Indore', 'Kolkata', 'Delhi',
       'Chandigarh', 'Jaipur', 'Chennai', 'Cape Town', 'Port Elizabeth',
       'Durban', 'Centurion', 'East London', 'Johannesburg', 'Kimberley',
       'Bloemfontein', 'Ahmedabad', 'Cuttack', 'Nagpur', 'Dharamsala',
       'Visakhapatnam', 'Pune', 'Raipur', 'Ranchi', 'Abu Dhabi',
       'Sharjah', 'Mohali', 'Bengaluru']

# Load the pipeline
@st.cache_data
def load_pipeline():
    with open('pipe.pkl', 'rb') as f:
        return pickle.load(f)

try:
    pipe = load_pipeline()
    st.title('IPL Win Predictor')

    col1, col2 = st.columns(2)

    with col1:
        batting_team = st.selectbox('Select the batting team', sorted(teams))
    with col2:
        bowling_team = st.selectbox('Select the bowling team', sorted(teams))

    selected_city = st.selectbox('Select host city', sorted(cities))

    target = st.number_input('Target', min_value=1, max_value=300, value=150)

    col3, col4, col5 = st.columns(3)

    with col3:
        score = st.number_input('Score', min_value=0, max_value=int(target), value=50)
    with col4:
        overs = st.number_input('Overs completed', min_value=0.0, max_value=20.0, value=10.0, step=0.1)
    with col5:
        wickets = st.number_input('Wickets out', min_value=0, max_value=10, value=3)

    if st.button('Predict Probability'):
        if batting_team == bowling_team:
            st.error("Batting and bowling teams cannot be the same!")
        elif overs <= 0:
            st.error("Overs completed must be greater than 0!")
        elif score >= target:
            st.success("Match already won! 🎉")
        else:
            runs_left = target - score
            balls_left = 120 - (overs * 6)
            wickets_remaining = 10 - wickets
            crr = score / overs if overs > 0 else 0
            rrr = (runs_left * 6) / balls_left if balls_left > 0 else 0

            # Encode the inputs
            try:
                batting_idx = pipe['team_encoder'].transform([batting_team])[0]
                bowling_idx = pipe['team_encoder'].transform([bowling_team])[0]
                city_idx = pipe['city_encoder'].transform([selected_city])[0]
                
                # Create feature vector
                features = [[batting_idx, bowling_idx, city_idx, runs_left, 
                           balls_left, wickets_remaining, target, crr, rrr]]
                
                # Predict
                result = pipe['model'].predict_proba(features)
                loss = result[0][0]
                win = result[0][1]
                
                # Display results
                st.success("Prediction Results:")
                
                col_a, col_b = st.columns(2)
                with col_a:
                    st.metric(
                        label=f"{batting_team} Win Probability",
                        value=f"{round(win*100)}%"
                    )
                with col_b:
                    st.metric(
                        label=f"{bowling_team} Win Probability", 
                        value=f"{round(loss*100)}%"
                    )
                
                # Show match situation
                st.info(f"""
                **Match Situation:**
                - Runs needed: {runs_left} in {balls_left} balls
                - Wickets remaining: {wickets_remaining}
                - Current Run Rate: {crr:.2f}
                - Required Run Rate: {rrr:.2f}
                """)
                
            except Exception as e:
                st.error(f"Error making prediction: {str(e)}")

except FileNotFoundError:
    st.error("❌ Pipeline file 'pipe.pkl' not found! Please run the pipeline creation script first.")
    st.info("Run: `python simple_pipeline.py` in your terminal to create the pipeline.")
except Exception as e:
    st.error(f"❌ Error loading pipeline: {str(e)}")
    st.info("Please check if the pipeline was created correctly.")