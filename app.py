"""
Loan Approval Prediction App
A machine learning application to predict loan approval status
"""

import gradio as gr
import pickle
import numpy as np
from datetime import datetime

# Load the trained model and scaler
print("Loading model and scaler...")
try:
    with open('loan_model.pkl', 'rb') as f:
        model = pickle.load(f)
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    print("Make sure 'loan_model.pkl' is in the same folder as app.py")

try:
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    print("✅ Scaler loaded successfully!")
except Exception as e:
    print(f"❌ Error loading scaler: {e}")
    print("Make sure 'scaler.pkl' is in the same folder as app.py")

def predict_loan_approval(
    no_of_dependents,
    education,
    self_employed,
    income_annum,
    loan_amount,
    loan_term,
    cibil_score,
    residential_assets_value,
    commercial_assets_value,
    luxury_assets_value,
    bank_asset_value
):
    """
    Predict loan approval based on applicant information
    
    Returns:
        tuple: (decision, details, confidence)
    """
    
    try:
        # Convert categorical variables to numeric (same as training)
        education_encoded = 1 if education == "Graduate" else 0
        self_employed_encoded = 1 if self_employed == "Yes" else 0
        
        # Create input array in the EXACT same order as training data
        # Order: no_of_dependents, education, self_employed, income_annum, loan_amount, 
        #        loan_term, cibil_score, residential_assets_value, commercial_assets_value,
        #        luxury_assets_value, bank_asset_value
        input_data = np.array([[
            no_of_dependents,
            education_encoded,
            self_employed_encoded,
            income_annum,
            loan_amount,
            loan_term,
            cibil_score,
            residential_assets_value,
            commercial_assets_value,
            luxury_assets_value,
            bank_asset_value
        ]])
        
        # Scale the input using the same scaler from training
        input_scaled = scaler.transform(input_data)
        
        # Make prediction
        prediction = model.predict(input_scaled)[0]
        
        # Get probability/confidence if model supports it
        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(input_scaled)[0]
            # Confidence is the probability of the predicted class
            confidence = probabilities[1] if prediction == 1 else probabilities[0]
        else:
            confidence = 0.0
        
        # Format the results
        if prediction == 1:
            decision = "✅ LOAN APPROVED"
            details = (
                f"**Good news!** Based on the applicant's profile, "
                f"the loan application is **likely to be approved**.\n\n"
                f"**Key factors:**\n"
                f"- CIBIL Score: {cibil_score}\n"
                f"- Income: ₹{income_annum:,.0f}\n"
                f"- Loan Amount: ₹{loan_amount:,.0f}\n"
                f"- Total Assets: ₹{residential_assets_value + commercial_assets_value + luxury_assets_value + bank_asset_value:,.0f}"
            )
            confidence_text = f"Model Confidence: **{confidence*100:.2f}%**"
        else:
            decision = "❌ LOAN REJECTED"
            details = (
                f"Based on the applicant's profile, "
                f"the loan application is **likely to be rejected**.\n\n"
                f"**Factors to improve:**\n"
                f"- CIBIL Score: {cibil_score} {'(Low - aim for 750+)' if cibil_score < 650 else ''}\n"
                f"- Debt-to-Income Ratio: {(loan_amount/income_annum):.2f} {'(High - aim for below 3)' if loan_amount/income_annum > 3 else ''}\n"
                f"- Consider building more assets or reducing loan amount"
            )
            confidence_text = f"Model Confidence: **{confidence*100:.2f}%**"
        
        return decision, details, confidence_text
        
    except Exception as e:
        error_msg = f"Error making prediction: {str(e)}"
        print(error_msg)
        return "❌ ERROR", error_msg, "N/A"

# Create the Gradio interface
with gr.Blocks(title="Loan Approval Predictor") as demo:
    
    gr.Markdown("""
    # 🏦 Loan Approval Prediction System
    
    ### Predict loan approval status using Machine Learning
    
    This AI-powered system analyzes applicant information to predict whether a loan application 
    will be approved or rejected. The model has been trained on thousands of historical loan applications.
    
    **Model Performance:**
    - Accuracy: 91.9%
    - Precision: 93.0%
    - Recall: 94.5%
    - F1-Score: 93.7%
    
    **How to use:**
    1. Fill in all the applicant details below
    2. Click the "Submit" button
    3. View the prediction result and confidence score
    
    💡 **Note:** This is a demonstration project. Real loan decisions involve additional factors and human judgment.
    """)
    
    with gr.Row():
        with gr.Column():
            no_of_dependents = gr.Slider(
                minimum=0,
                maximum=5,
                step=1,
                value=2,
                label="Number of Dependents",
                info="How many people financially depend on the applicant?"
            )
            
            education = gr.Dropdown(
                choices=["Graduate", "Not Graduate"],
                value="Graduate",
                label="Education Level",
                info="Highest educational qualification"
            )
            
            self_employed = gr.Dropdown(
                choices=["Yes", "No"],
                value="No",
                label="Self Employed",
                info="Is the applicant self-employed?"
            )
            
            income_annum = gr.Number(
                value=5000000,
                label="Annual Income (₹)",
                info="Total yearly income in Indian Rupees"
            )
            
            loan_amount = gr.Number(
                value=20000000,
                label="Loan Amount Requested (₹)",
                info="How much loan is being requested?"
            )
            
            loan_term = gr.Slider(
                minimum=2,
                maximum=20,
                step=1,
                value=12,
                label="Loan Term (months)",
                info="Repayment period in months"
            )
        
        with gr.Column():
            cibil_score = gr.Slider(
                minimum=300,
                maximum=900,
                step=1,
                value=650,
                label="CIBIL Score",
                info="Credit score (300-900, higher is better)"
            )
            
            residential_assets_value = gr.Number(
                value=5000000,
                label="Residential Assets Value (₹)",
                info="Total value of residential property owned"
            )
            
            commercial_assets_value = gr.Number(
                value=3000000,
                label="Commercial Assets Value (₹)",
                info="Total value of commercial property owned"
            )
            
            luxury_assets_value = gr.Number(
                value=10000000,
                label="Luxury Assets Value (₹)",
                info="Value of luxury items (cars, jewelry, etc.)"
            )
            
            bank_asset_value = gr.Number(
                value=5000000,
                label="Bank Assets Value (₹)",
                info="Total savings in bank accounts"
            )
    
    predict_btn = gr.Button("🔮 Predict Loan Approval", variant="primary", size="lg")
    
    with gr.Row():
        with gr.Column():
            decision_output = gr.Textbox(label="Decision", show_label=True)
        with gr.Column():
            details_output = gr.Markdown(label="Details")
        with gr.Column():
            confidence_output = gr.Markdown(label="Confidence")
    
    # Examples section
    gr.Markdown("### 📋 Try These Example Cases")
    gr.Examples(
        examples=[
            # Example 1: Strong candidate - Should be Approved
            [2, "Graduate", "No", 9600000, 29900000, 12, 778, 2400000, 17600000, 22700000, 8000000],
            # Example 2: Weak candidate - Should be Rejected
            [0, "Not Graduate", "Yes", 4100000, 12200000, 8, 417, 2700000, 2200000, 8800000, 3300000],
            # Example 3: Average candidate
            [3, "Graduate", "No", 7000000, 22000000, 15, 680, 8000000, 5000000, 12000000, 6000000],
            # Example 4: High earner, high CIBIL
            [1, "Graduate", "Yes", 12000000, 35000000, 10, 820, 15000000, 10000000, 25000000, 12000000],
        ],
        inputs=[
            no_of_dependents, education, self_employed, income_annum, loan_amount,
            loan_term, cibil_score, residential_assets_value, commercial_assets_value,
            luxury_assets_value, bank_asset_value
        ],
        label="Click any example to auto-fill the form"
    )
    
    # Connect the button to the prediction function
    predict_btn.click(
        fn=predict_loan_approval,
        inputs=[
            no_of_dependents, education, self_employed, income_annum, loan_amount,
            loan_term, cibil_score, residential_assets_value, commercial_assets_value,
            luxury_assets_value, bank_asset_value
        ],
        outputs=[decision_output, details_output, confidence_output]
    )
    
    gr.Markdown("""
    ---
    
    ### About This Project
    
    This loan approval predictor uses machine learning to analyze multiple factors:
    
    - **Credit Score (CIBIL)**: Primary indicator of creditworthiness
    - **Income vs Loan Amount**: Debt-to-income ratio analysis
    - **Asset Portfolio**: Residential, commercial, luxury, and liquid assets
    - **Employment & Education**: Stability and earning potential indicators
    - **Family Size**: Number of dependents affecting financial capacity
    
    **Technology Stack:**
    - Python & scikit-learn for model training
    - Logistic Regression algorithm (91.9% accuracy)
    - Gradio for the web interface
    - Hugging Face Spaces for deployment
    
    **Dataset:**
    - 4,269 loan applications
    - 11 features analyzed
    - Balanced representation of approved and rejected cases
    
    **Disclaimer:** This model is for educational and demonstration purposes only. 
    It should not be used as the sole basis for actual loan approval decisions.
    
    ---
    
    **Created by:** [Your Name] | **GitHub:** [Your GitHub Profile] | **LinkedIn:** [Your LinkedIn]
    
    *Feel free to try different scenarios and see how various factors affect loan approval!*
    """)

# Launch the application
if __name__ == "__main__":
    demo.launch()
