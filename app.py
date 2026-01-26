import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("models/best_model.pkl")

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        text-align: center;
        padding: 2rem 0;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .main-header h1 {
        margin: 0;
        font-size: 2.5rem;
        font-weight: 700;
    }
    .main-header p {
        margin: 0.5rem 0 0 0;
        font-size: 1.1rem;
        opacity: 0.9;
    }
    .section-header {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #667eea;
        margin: 1.5rem 0 1rem 0;
    }
    .section-header h3 {
        margin: 0;
        color: #2c3e50;
    }
    .stButton>button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-size: 1.2rem;
        font-weight: 600;
        padding: 0.75rem 2rem;
        border-radius: 8px;
        border: none;
        transition: transform 0.2s;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
    }
    .prediction-card {
        background: white;
        padding: 2rem;
        border-radius: 12px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        margin-top: 2rem;
    }
    div[data-testid="stMetricValue"] {
        font-size: 2rem;
        font-weight: 700;
    }
    </style>
    """, unsafe_allow_html=True)

# Header
st.markdown("""
    <div class="main-header">
        <h1>📊 Customer Churn Prediction System</h1>
        <p>Predict customer retention risk using machine learning</p>
    </div>
    """, unsafe_allow_html=True)

# ----------------- SIDEBAR -----------------
with st.sidebar:
    st.markdown("### 👤 Customer Information")
    st.markdown("---")
    
    with st.expander("📋 Demographics", expanded=True):
        gender = st.selectbox("Gender", ["Male", "Female"], key="gender")
        seniorcitizen = st.selectbox("Senior Citizen", [0, 1], 
                                     format_func=lambda x: "Yes" if x == 1 else "No", 
                                     key="senior")
        partner = st.selectbox("Has Partner?", ["Yes", "No"], key="partner")
        dependents = st.selectbox("Has Dependents?", ["Yes", "No"], key="dependents")
        tenure = st.slider("Tenure (months)", 0, 72, 12, 
                          help="How long the customer has been with the service", 
                          key="tenure")
    
    with st.expander("💳 Billing Details", expanded=True):
        monthlycharges = st.number_input("Monthly Charges ($)", 
                                         min_value=0.0, value=70.0, step=5.0,
                                         key="monthly")
        totalcharges = st.number_input("Total Charges ($)", 
                                        min_value=0.0, value=1000.0, step=50.0,
                                        key="total")
        paperlessbilling = st.selectbox("Paperless Billing", ["Yes", "No"], key="paperless")
        paymentmethod = st.selectbox("Payment Method", 
            ["Electronic check", "Mailed check", 
             "Bank transfer (automatic)", "Credit card (automatic)"],
            key="payment")
    
    with st.expander("💰 Customer Value", expanded=True):
        cltv = st.number_input("Customer Lifetime Value ($)", 
                               min_value=0, value=4000, step=100,
                               help="Predicted total value of customer relationship",
                               key="cltv")
    
    with st.expander("📍 Location", expanded=False):
        latitude = st.number_input("Latitude", value=34.0, key="lat")
        longitude = st.number_input("Longitude", value=-118.0, key="lon")

# ----------------- MAIN AREA -----------------
st.markdown('<div class="section-header"><h3>📡 Services & Subscription</h3></div>', 
            unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["📞 Communication", "🌐 Internet Services", "📺 Entertainment"])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        phoneservice = st.selectbox("Phone Service", ["Yes", "No"], key="phone")
    with col2:
        multiplelines = st.selectbox("Multiple Lines", 
                                     ["Yes", "No", "No phone service"], 
                                     key="lines")
    
    internetservice = st.selectbox("Internet Service", 
                                   ["DSL", "Fiber optic", "No"], 
                                   key="internet")

with tab2:
    col1, col2, col3 = st.columns(3)
    with col1:
        onlinesecurity = st.selectbox("Online Security", 
                                      ["Yes", "No", "No internet service"], 
                                      key="security")
    with col2:
        onlinebackup = st.selectbox("Online Backup", 
                                    ["Yes", "No", "No internet service"], 
                                    key="backup")
    with col3:
        deviceprotection = st.selectbox("Device Protection", 
                                        ["Yes", "No", "No internet service"], 
                                        key="protection")
    
    techsupport = st.selectbox("Tech Support", 
                               ["Yes", "No", "No internet service"], 
                               key="tech")

with tab3:
    col1, col2 = st.columns(2)
    with col1:
        streamingtv = st.selectbox("Streaming TV", 
                                   ["Yes", "No", "No internet service"], 
                                   key="tv")
    with col2:
        streamingmovies = st.selectbox("Streaming Movies", 
                                       ["Yes", "No", "No internet service"], 
                                       key="movies")

st.markdown('<div class="section-header"><h3>📄 Contract Information</h3></div>', 
            unsafe_allow_html=True)

contract = st.selectbox("Contract Type", 
                        ["Month-to-month", "One year", "Two year"],
                        help="Longer contracts typically have lower churn rates",
                        key="contract")

# ----------------- BUILD INPUT DATA -----------------
input_data = pd.DataFrame([{
    "gender": gender,
    "seniorcitizen": seniorcitizen,
    "partner": partner,
    "dependents": dependents,
    "tenure": tenure,
    "phoneservice": phoneservice,
    "multiplelines": multiplelines,
    "internetservice": internetservice,
    "onlinesecurity": onlinesecurity,
    "onlinebackup": onlinebackup,
    "deviceprotection": deviceprotection,
    "techsupport": techsupport,
    "streamingtv": streamingtv,
    "streamingmovies": streamingmovies,
    "contract": contract,
    "paperlessbilling": paperlessbilling,
    "paymentmethod": paymentmethod,
    "monthlycharges": monthlycharges,
    "totalcharges": totalcharges,
    "latitude": latitude,
    "longitude": longitude,
    "cltv": cltv
}])

# ----------------- PREDICTION -----------------
st.markdown("<br>", unsafe_allow_html=True)

col_left, col_center, col_right = st.columns([1, 2, 1])
with col_center:
    predict_btn = st.button("🔮 Predict Churn Risk", use_container_width=True)

if predict_btn:
    with st.spinner("Analyzing customer data..."):
        prob = model.predict_proba(input_data)[0][1]
        prediction = model.predict(input_data)[0]
    
    st.markdown('<div class="section-header"><h3>📊 Prediction Results</h3></div>', 
                unsafe_allow_html=True)
    
    # Results in columns
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        # Risk gauge
        st.markdown(f"""
            <div style='text-align: center; padding: 1rem;'>
                <h2 style='color: #2c3e50; margin-bottom: 0.5rem;'>Churn Probability</h2>
                <h1 style='font-size: 3.5rem; margin: 0; 
                    color: {"#e74c3c" if prob > 0.6 else "#f39c12" if prob > 0.4 else "#27ae60"};'>
                    {prob:.1%}
                </h1>
            </div>
        """, unsafe_allow_html=True)
        
        # Progress bar with color
        if prob > 0.6:
            st.markdown("🔴 **HIGH RISK**")
        elif prob > 0.4:
            st.markdown("🟡 **MODERATE RISK**")
        else:
            st.markdown("🟢 **LOW RISK**")
        
        st.progress(prob)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Detailed insights
    col1, col2 = st.columns(2)
    
    with col1:
        if prediction == 1:
            st.error("### ⚠️ Customer Likely to Churn")
            st.markdown("""
                **Risk Factors:**
                - High churn probability detected
                - Immediate intervention recommended
                - Review customer satisfaction
            """)
        else:
            st.success("### ✅ Customer Likely to Stay")
            st.markdown("""
                **Positive Indicators:**
                - Low churn probability
                - Customer appears satisfied
                - Continue quality service
            """)
    
    with col2:
        st.info("### 💡 Recommended Actions")
        if prob > 0.7:
            st.markdown("""
                - **Priority**: Contact immediately
                - Offer special retention package
                - Conduct satisfaction survey
                - Consider service upgrades
                - Assign account manager
            """)
        elif prob > 0.4:
            st.markdown("""
                - Monitor account activity
                - Send engagement campaigns
                - Offer loyalty rewards
                - Check service quality
            """)
        else:
            st.markdown("""
                - Maintain current service level
                - Continue regular engagement
                - Consider upsell opportunities
                - Build long-term relationship
            """)
    
    # Summary metrics
    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Tenure", f"{tenure} months")
    col2.metric("Monthly Charges", f"${monthlycharges:.2f}")
    col3.metric("Contract", contract)
    col4.metric("CLTV", f"${cltv:,}")