import streamlit as st
import pandas as pd
import pickle
import numpy as np

# Page setup
st.set_page_config(
    page_title="Stress Predictor",
    page_icon="🧠",
    layout="centered"
)

# Simple, clean CSS
st.markdown("""
    <style>
    .main {
        max-width: 900px;
        padding: 2rem;
    }
    h1 {
        color: #667eea;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .stButton>button {
        width: 100%;
        height: 60px;
        font-size: 20px;
        font-weight: bold;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 12px;
        margin-top: 2rem;
    }
    .stButton>button:hover {
        opacity: 0.9;
    }
    .result-box {
        text-align: center;
        padding: 2rem;
        border-radius: 15px;
        margin: 2rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Load model
@st.cache_resource
def load_model():
    with open('models/best_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('data/processed/preprocessor.pkl', 'rb') as f:
        preprocessor = pickle.load(f)
    return model, preprocessor

model, preprocessor = load_model()

# Header
st.title("🧠 Stress Level Predictor")
st.markdown("##### Answer these questions about your daily life")
st.markdown("---")

# Input sections
st.subheader("😴 Sleep & Energy")
col1, col2 = st.columns(2)
with col1:
    sleep_hours = st.slider("Hours of sleep", 2.0, 12.0, 7.0, 0.5)
with col2:
    fatigue_level = st.slider("Fatigue level (1-10)", 1, 10, 5)

st.subheader("💪 Activity")
col1, col2 = st.columns(2)
with col1:
    exercise_minutes = st.slider("Exercise (minutes)", 0, 150, 30, 1)
with col2:
    social_hours = st.slider("Social time (hours)", 0.0, 6.0, 2.0, 0.1)

st.subheader("📋 Work")
col1, col2 = st.columns(2)
with col1:
    daily_tasks = st.slider("Pending tasks", 0, 10, 5, 1)
with col2:
    interruptions = st.slider("Daily interruptions", 0, 15, 5, 1)

st.subheader("📱 Digital Life")
col1, col2 = st.columns(2)
with col1:
    screen_time = st.slider("Screen time (hours)", 0.0, 13.0, 5.0, 0.1)
with col2:
    coffee_cups = st.slider("Coffee cups", 0, 6, 2, 1)

st.subheader("😊 Mental State")
mood_score = st.slider("Mood score (1-10)", 1, 10, 7)

st.subheader("🍽️ Other")
col1, col2 = st.columns(2)
with col1:
    diet_quality = st.selectbox("Diet quality", ["poor", "average", "good"], index=1)
with col2:
    weather = st.selectbox("Weather", ["sunny", "rainy", "cloudy", "snowy"])

# Predict button
if st.button("🔮 Check My Stress Level"):
    
    # Prepare input
    input_data = pd.DataFrame({
        'sleep_hours': [sleep_hours],
        'exercise_minutes': [exercise_minutes],
        'daily_pending_tasks': [daily_tasks],
        'screen_time': [screen_time],
        'social_hours': [social_hours],
        'coffee_cups': [coffee_cups],
        'fatigue_level': [fatigue_level],
        'interruptions': [interruptions],
        'mood_score': [mood_score],
        'diet_quality': [diet_quality],
        'weather': [weather]
    })
    
    # Add lifestyle score
    input_data['Lifestyle_Score'] = (
        0.80 * input_data['daily_pending_tasks'] +
        0.28 * input_data['interruptions'] +
        0.10 * input_data['fatigue_level'] +
        -0.30 * input_data['sleep_hours']
    )
    
    # Predict
    input_processed = preprocessor.transform(input_data)
    prediction = model.predict(input_processed)[0]
    
    # Show result
    st.markdown("---")
    st.markdown("## 📊 Your Result")
    
    # Determine status
    if prediction < 3.5:
        color = "#28a745"
        bg_color = "#d4edda"
        status = "Low Stress ✅"
        message = "You're doing great! Keep it up."
    elif prediction < 6.5:
        color = "#ffc107"
        bg_color = "#fff3cd"
        status = "Moderate Stress ⚠️"
        message = "Consider some stress-relief activities."
    else:
        color = "#dc3545"
        bg_color = "#f8d7da"
        status = "High Stress 🚨"
        message = "Time to take action and reduce your stress!"
    
    # Display result box
    st.markdown(f"""
        <div class="result-box" style="background-color: {bg_color}; border: 3px solid {color};">
            <h1 style="color: {color}; font-size: 72px; margin: 0;">{prediction:.1f}/10</h1>
            <h2 style="color: {color}; margin: 1rem 0;">{status}</h2>
            <p style="font-size: 18px; color: #333;">{message}</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Recommendations
    st.markdown("## 💡 What You Can Do")
    
    recommendations = []
    
    if sleep_hours < 7:
        recommendations.append("😴 **Get more sleep** - Aim for 7-8 hours per night")
    
    if daily_tasks > 10:
        recommendations.append("📝 **Reduce your tasks** - Focus on top 3 priorities")
    
    if screen_time > 8:
        recommendations.append("📱 **Less screen time** - Take regular breaks from screens")
    
    if coffee_cups > 3:
        recommendations.append("☕ **Cut back on caffeine** - Limit to 2-3 cups per day")
    
    if fatigue_level > 7:
        recommendations.append("💤 **Rest more** - Take breaks and listen to your body")
    
    if interruptions > 10:
        recommendations.append("🔕 **Minimize distractions** - Set focused work periods")
    
    if mood_score < 5:
        recommendations.append("😊 **Boost your mood** - Do activities that make you happy")
    
    if recommendations:
        for rec in recommendations:
            st.info(rec)
    else:
        st.success("🎉 **Perfect balance!** You're doing everything right!")

# Footer
st.markdown("---")
st.markdown("##### About This Tool")
st.markdown("""
This AI uses a Random Forest model trained on 2000 samples with 92% accuracy.
It analyzes 15 lifestyle factors to predict your stress level.

**Key factors:** Daily tasks (80%), Interruptions (28%), Sleep (-30%), Fatigue (10%)
""")

