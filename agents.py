import os
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

load_dotenv()

# Initialize HuggingFace client
client = InferenceClient(
    token=os.getenv("HUGGINGFACE_API_TOKEN")
)

MODEL = "meta-llama/Llama-3.2-3B-Instruct"

def call_llm(prompt):
    """Call HuggingFace LLM"""
    response = client.chat_completion(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=500,
        temperature=0.7
    )
    return response.choices[0].message.content.strip()


# ─── AGENT 1: RISK ANALYST ───
def risk_analyst_agent(profile):
    prompt = f"""
You are an expert financial risk analyst.
Analyse this financial profile and explain the key risk factors clearly.
Be specific and professional. Keep response under 150 words.

Financial Profile:
- Age: {profile['age']}
- Annual Income: ${profile['income']:,}
- Loan Amount Requested: ${profile['loan_amount']:,}
- Credit Score: {profile['credit_score']}
- Employment Years: {profile['employment_years']}
- Existing Debt: ${profile['existing_debt']:,}
- Number of Credit Cards: {profile['num_credit_cards']}
- Missed Payments: {profile['missed_payments']}
- Loan Purpose: {profile['loan_purpose']}
- Marital Status: {profile['marital_status']}
- ML Risk Prediction: {profile['risk_level']}
- Risk Probability: {profile['risk_probability']}%

Provide a professional risk analysis:
"""
    return call_llm(prompt)


# ─── AGENT 2: FINANCIAL ADVISOR ───
def financial_advisor_agent(profile):
    prompt = f"""
You are a helpful financial advisor.
Based on this person's financial profile and risk level,
give 4 specific, actionable recommendations to improve their 
financial health. Be practical and encouraging.
Keep response under 200 words.

Profile Summary:
- Income: ${profile['income']:,}
- Credit Score: {profile['credit_score']}
- Existing Debt: ${profile['existing_debt']:,}
- Missed Payments: {profile['missed_payments']}
- Risk Level: {profile['risk_level']}
- Loan Purpose: {profile['loan_purpose']}

Provide 4 specific recommendations:
"""
    return call_llm(prompt)


# ─── AGENT 3: REPORT WRITER ───
def report_writer_agent(profile, analysis, recommendations):
    prompt = f"""
You are a professional financial report writer.
Write a concise executive summary for this financial risk assessment.
Keep it under 100 words. Professional tone.

Risk Level: {profile['risk_level']}
Key Analysis: {analysis[:200]}
Top Recommendations: {recommendations[:200]}

Write executive summary:
"""
    return call_llm(prompt)


def run_all_agents(profile):
    """Run all 3 agents sequentially"""
    print("Agent 1: Running Risk Analyst...")
    analysis = risk_analyst_agent(profile)
    
    print("Agent 2: Running Financial Advisor...")
    recommendations = financial_advisor_agent(profile)
    
    print("Agent 3: Running Report Writer...")
    executive_summary = report_writer_agent(
        profile, analysis, recommendations
    )
    
    return {
        "analysis": analysis,
        "recommendations": recommendations,
        "executive_summary": executive_summary
    }


# ─── TEST ───
if __name__ == "__main__":
    test_profile = {
        "age": 32,
        "income": 45000,
        "loan_amount": 200000,
        "credit_score": 550,
        "employment_years": 2,
        "existing_debt": 25000,
        "num_credit_cards": 4,
        "missed_payments": 3,
        "loan_purpose": "home",
        "marital_status": "single",
        "risk_level": "High",
        "risk_probability": 87
    }
    
    results = run_all_agents(test_profile)
    
    print("\n" + "="*50)
    print("RISK ANALYSIS:")
    print(results["analysis"])
    print("\n" + "="*50)
    print("RECOMMENDATIONS:")
    print(results["recommendations"])
    print("\n" + "="*50)
    print("EXECUTIVE SUMMARY:")
    print(results["executive_summary"])