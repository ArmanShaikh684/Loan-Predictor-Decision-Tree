import os
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)
model = joblib.load(Path(__file__).parent / "decision_tree.pkl")

# Label-encoded in alphabetical order (option position = encoded value).
# Change these lists if your training notebook encoded them differently.
CHOICES = {
    "person_gender": ["female", "male"],
    "person_education": ["Associate", "Bachelor", "Doctorate", "High School", "Master"],
    "person_home_ownership": ["MORTGAGE", "OTHER", "OWN", "RENT"],
    "loan_intent": ["DEBTCONSOLIDATION", "EDUCATION", "HOMEIMPROVEMENT", "MEDICAL", "PERSONAL", "VENTURE"],
    "previous_loan_defaults_on_file": ["No", "Yes"],
}
NUMBERS = {  # name: (min, max, step, example)
    "person_age": (18, 100, 1, 28),
    "person_income": (1000, 10000000, 1, 60000),
    "person_emp_exp": (0, 70, 1, 4),
    "loan_amnt": (500, 100000, 1, 8000),
    "loan_int_rate": (1, 40, 0.01, 11),
    "cb_person_cred_hist_length": (0, 60, 1, 5),
    "credit_score": (300, 850, 1, 650),
}
TITLES = {
    "person_age": "Age",
    "person_gender": "Gender",
    "person_education": "Education",
    "person_income": "Annual income",
    "person_emp_exp": "Work experience (years)",
    "person_home_ownership": "Home ownership",
    "loan_amnt": "Loan amount",
    "loan_intent": "Loan purpose",
    "loan_int_rate": "Interest rate (%)",
    "cb_person_cred_hist_length": "Credit history (years)",
    "credit_score": "Credit score",
    "previous_loan_defaults_on_file": "Previous loan default",
}
FEATURES = list(model.feature_names_in_)
# loan_percent_income is calculated, so it is not asked in the form.
FIELDS = [f for f in FEATURES if f != "loan_percent_income"]

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Loan Approval Predictor</title>
<link href="https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700&display=swap" rel="stylesheet">
<style>
*{box-sizing:border-box}
body{margin:0;background:#e9f0f3;color:#102a43;font:15px/1.5 Sora,system-ui,sans-serif}
header{background:#0b3c49;color:#fff;padding:40px 20px 90px}
.wrap{max-width:980px;margin:auto}
h1{margin:0 0 6px;font-size:clamp(26px,5vw,40px)}
header p{margin:0;color:#b8dbd9}
main{display:grid;grid-template-columns:1.6fr 1fr;gap:20px;margin-top:-55px;padding:0 20px 30px}
section{background:#fff;border-radius:14px;padding:26px;box-shadow:0 12px 30px #0b3c491a}
h2{margin:0 0 18px;font-size:19px}
form{display:grid;grid-template-columns:1fr 1fr;gap:16px}
label{font-weight:600;font-size:13px}
input,select{display:block;width:100%;margin-top:6px;padding:11px;border:1px solid #bccdd6;border-radius:8px;font:inherit;background:#f8fbfc;color:inherit}
:focus-visible{outline:3px solid #f2a541;outline-offset:1px}
button{grid-column:1/-1;padding:14px;border:0;border-radius:8px;background:#0f766e;color:#fff;font:600 16px Sora,sans-serif;cursor:pointer}
button:hover{background:#0b5f59}
.verdict{font-size:30px;font-weight:700;margin:0 0 20px;color:#0f766e}
.bar{height:10px;background:#e3ecef;border-radius:9px;margin:5px 0 14px;overflow:hidden}
.bar i{display:block;height:100%;background:#0f766e}
.row{display:flex;justify-content:space-between}
.note{font-size:12px;color:#52677a;border-top:1px solid #d9e4e9;padding-top:12px}
.error{color:#a61b1b}
@media(max-width:720px){main{grid-template-columns:1fr}form{grid-template-columns:1fr}}
</style>
</head>
<body>
<header><div class="wrap"><h1>Loan Approval Predictor</h1><p>Enter applicant and loan details to check the predicted decision.</p></div></header>
<main class="wrap">
<section>
<h2>Application details</h2>
<form method="post" action="/#result">
{% for name in features %}
<label>{{ titles[name] }}
{% if name in choices %}
<select name="{{ name }}" required>
<option value="">Select</option>
{% for c in choices[name] %}<option {% if values.get(name) == c %}selected{% endif %}>{{ c }}</option>{% endfor %}
</select>
{% else %}
{% set n = numbers[name] %}
<input type="number" name="{{ name }}" min="{{ n[0] }}" max="{{ n[1] }}" step="{{ n[2] }}" value="{{ values.get(name, n[3]) }}" required>
{% endif %}
</label>
{% endfor %}
<button>Check loan decision</button>
</form>
</section>
<section id="result" aria-live="polite">
<h2>Prediction</h2>
{% if error %}<p class="error">{{ error }}</p>
{% elif result %}
<p class="verdict {{ 'error' if result == 'Rejected' }}">{{ result }}</p>
<p>Loan amount is {{ share }}% of annual income.</p>
{% else %}<p>Fill in the details and select Check loan decision.</p>{% endif %}
<p class="note">For learning and demonstration only. This is not a real lending decision.</p>
</section>
</main>
</body>
</html>"""


def parse(form):
    row = {}
    for name in FIELDS:
        raw = form.get(name, "")
        if name in CHOICES:
            if raw not in CHOICES[name]:
                raise ValueError(f"Choose a value for {TITLES[name]}.")
            row[name] = CHOICES[name].index(raw)
        else:
            low, high = NUMBERS[name][:2]
            try:
                value = float(raw)
            except ValueError:
                raise ValueError(f"Enter a number for {TITLES[name]}.")
            if not low <= value <= high:
                raise ValueError(f"{TITLES[name]} must be between {low} and {high}.")
            row[name] = value
    row["loan_percent_income"] = round(row["loan_amnt"] / row["person_income"], 2)
    return pd.DataFrame([row], columns=FEATURES)


@app.route("/", methods=["GET", "POST"])
def home():
    result = error = share = None
    if request.method == "POST":
        try:
            data = parse(request.form)
            result = "Approved" if model.predict(data)[0] == 1 else "Rejected"
            share = round(data["loan_percent_income"].iloc[0] * 100)
        except ValueError as e:
            error = str(e)
    return render_template_string(PAGE, features=FIELDS, titles=TITLES, choices=CHOICES,
                                  numbers=NUMBERS, values=request.form, result=result,
                                  share=share, error=error)


@app.route("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
