"""
Loan Approval Predictor - Flask app for Render.

Expects `decision_tree.pkl` in the same folder as this file.
Run locally:   python app.py
On Render:     gunicorn app:app
"""
import os
import pickle

import pandas as pd
from flask import Flask, jsonify, render_template_string, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "decision_tree.pkl")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

FEATURE_ORDER = list(model.feature_names_in_)

# ---------------------------------------------------------------------------
# Category -> integer codes the model was trained on (alphabetical label
# encoding, which matches the model's behaviour). If you trained with a
# different encoding, change the numbers here and nothing else.
# ---------------------------------------------------------------------------
CATEGORIES = {
    "person_gender": {"Female": 0, "Male": 1},
    "person_education": {
        "Associate": 0,
        "Bachelor": 1,
        "Doctorate": 2,
        "High School": 3,
        "Master": 4,
    },
    "person_home_ownership": {"Mortgage": 0, "Other": 1, "Own": 2, "Rent": 3},
    "loan_intent": {
        "Debt Consolidation": 0,
        "Education": 1,
        "Home Improvement": 2,
        "Medical": 3,
        "Personal": 4,
        "Venture": 5,
    },
    "previous_loan_defaults_on_file": {"No": 0, "Yes": 1},
}

# (min, max) for numeric inputs
NUMERIC_RULES = {
    "person_age": (18, 100),
    "person_income": (1, 10_000_000),
    "person_emp_exp": (0, 80),
    "loan_amnt": (1, 10_000_000),
    "loan_int_rate": (0, 40),
    "cb_person_cred_hist_length": (0, 80),
    "credit_score": (300, 850),
}

app = Flask(__name__)


def build_features(data):
    """Validate raw form/JSON data and return a one-row DataFrame."""
    row = {}

    for name, (lo, hi) in NUMERIC_RULES.items():
        raw = data.get(name)
        if raw in (None, ""):
            raise ValueError(f"'{name}' is required.")
        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise ValueError(f"'{name}' must be a number.")
        if not lo <= value <= hi:
            raise ValueError(f"'{name}' must be between {lo} and {hi}.")
        row[name] = value

    for name, options in CATEGORIES.items():
        raw = data.get(name)
        if raw not in options:
            raise ValueError(f"'{name}' must be one of: {', '.join(options)}.")
        row[name] = options[raw]

    # Derived field: loan amount as a share of income
    row["loan_percent_income"] = round(row["loan_amnt"] / row["person_income"], 2)

    return pd.DataFrame([row])[FEATURE_ORDER], row["loan_percent_income"]


PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Loan Approval Predictor</title>
<style>
  :root {
    --bg: #f3f5fb;
    --card: #ffffff;
    --text: #1c2237;
    --muted: #6b7491;
    --border: #dde2f0;
    --primary: #4f46e5;
    --primary-dark: #4338ca;
    --ok: #12805c;
    --ok-bg: #e6f6ef;
    --bad: #b42318;
    --bad-bg: #fdeceb;
    --shadow: 0 10px 30px rgba(31, 41, 90, .08);
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #0f1220;
      --card: #181c30;
      --text: #e8ebf7;
      --muted: #93a0c4;
      --border: #2b3150;
      --primary: #7c83ff;
      --primary-dark: #6a71f0;
      --ok: #4ade9c;
      --ok-bg: #11302a;
      --bad: #ff8a80;
      --bad-bg: #3a1a1c;
      --shadow: 0 10px 30px rgba(0, 0, 0, .35);
    }
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }
  header {
    background: linear-gradient(135deg, #4f46e5, #7c3aed);
    color: #fff;
    padding: 44px 20px 90px;
    text-align: center;
  }
  header h1 { margin: 0 0 6px; font-size: clamp(1.6rem, 4vw, 2.2rem); }
  header p { margin: 0; opacity: .9; }
  main { max-width: 860px; margin: -60px auto 40px; padding: 0 16px; }
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 16px;
    box-shadow: var(--shadow);
    padding: 28px;
  }
  fieldset { border: 0; margin: 0 0 26px; padding: 0; }
  legend {
    font-weight: 700;
    font-size: 1.02rem;
    padding: 0 0 12px;
    width: 100%;
    border-bottom: 1px solid var(--border);
    margin-bottom: 16px;
  }
  .grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 16px 20px; }
  @media (max-width: 640px) { .grid { grid-template-columns: 1fr; } .card { padding: 20px; } }
  label { display: block; font-size: .85rem; font-weight: 600; margin-bottom: 6px; }
  .hint { font-weight: 400; color: var(--muted); }
  input, select {
    width: 100%;
    padding: 11px 12px;
    font-size: .95rem;
    color: var(--text);
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    outline: none;
    transition: border-color .15s, box-shadow .15s;
  }
  input:focus, select:focus {
    border-color: var(--primary);
    box-shadow: 0 0 0 3px rgba(124, 131, 255, .25);
  }
  .derived {
    background: var(--bg);
    border: 1px dashed var(--border);
    border-radius: 10px;
    padding: 11px 12px;
    font-size: .95rem;
    color: var(--muted);
  }
  button {
    width: 100%;
    padding: 14px;
    font-size: 1rem;
    font-weight: 700;
    color: #fff;
    background: var(--primary);
    border: 0;
    border-radius: 12px;
    cursor: pointer;
    transition: background .15s, transform .05s;
  }
  button:hover { background: var(--primary-dark); }
  button:active { transform: scale(.99); }
  button:disabled { opacity: .6; cursor: wait; }
  #result { margin-top: 24px; display: none; }
  .result-box {
    border-radius: 14px;
    padding: 22px;
    text-align: center;
    border: 1px solid transparent;
  }
  .result-box.ok { background: var(--ok-bg); color: var(--ok); border-color: var(--ok); }
  .result-box.bad { background: var(--bad-bg); color: var(--bad); border-color: var(--bad); }
  .result-box h2 { margin: 0 0 4px; font-size: 1.5rem; }
  .result-box p { margin: 0; color: var(--text); opacity: .85; }
  .error { background: var(--bad-bg); color: var(--bad); border: 1px solid var(--bad); border-radius: 12px; padding: 14px; }
  .bar { height: 10px; background: rgba(128,128,128,.25); border-radius: 99px; margin: 14px auto 6px; max-width: 360px; overflow: hidden; }
  .bar span { display: block; height: 100%; background: currentColor; border-radius: 99px; }
  footer { text-align: center; color: var(--muted); font-size: .8rem; padding: 0 16px 30px; }
</style>
</head>
<body>
<header>
  <h1>Loan Approval Predictor</h1>
  <p>Fill in the applicant details to get an instant decision from a Decision Tree model.</p>
</header>

<main>
  <div class="card">
    <form id="loan-form" novalidate>

      <fieldset>
        <legend>Applicant</legend>
        <div class="grid">
          <div>
            <label for="person_age">Age <span class="hint">(years)</span></label>
            <input type="number" id="person_age" name="person_age" min="18" max="100" value="30" required>
          </div>
          <div>
            <label for="person_gender">Gender</label>
            <select id="person_gender" name="person_gender">
              {% for opt in categories.person_gender %}<option>{{ opt }}</option>{% endfor %}
            </select>
          </div>
          <div>
            <label for="person_education">Education</label>
            <select id="person_education" name="person_education">
              {% for opt in categories.person_education %}<option {{ 'selected' if opt == 'Bachelor' }}>{{ opt }}</option>{% endfor %}
            </select>
          </div>
          <div>
            <label for="person_home_ownership">Home ownership</label>
            <select id="person_home_ownership" name="person_home_ownership">
              {% for opt in categories.person_home_ownership %}<option {{ 'selected' if opt == 'Rent' }}>{{ opt }}</option>{% endfor %}
            </select>
          </div>
        </div>
      </fieldset>

      <fieldset>
        <legend>Income &amp; Employment</legend>
        <div class="grid">
          <div>
            <label for="person_income">Annual income <span class="hint">(amount)</span></label>
            <input type="number" id="person_income" name="person_income" min="1" step="any" value="60000" required>
          </div>
          <div>
            <label for="person_emp_exp">Work experience <span class="hint">(years)</span></label>
            <input type="number" id="person_emp_exp" name="person_emp_exp" min="0" max="80" value="5" required>
          </div>
        </div>
      </fieldset>

      <fieldset>
        <legend>Loan Details</legend>
        <div class="grid">
          <div>
            <label for="loan_amnt">Loan amount</label>
            <input type="number" id="loan_amnt" name="loan_amnt" min="1" step="any" value="10000" required>
          </div>
          <div>
            <label for="loan_intent">Loan purpose</label>
            <select id="loan_intent" name="loan_intent">
              {% for opt in categories.loan_intent %}<option {{ 'selected' if opt == 'Personal' }}>{{ opt }}</option>{% endfor %}
            </select>
          </div>
          <div>
            <label for="loan_int_rate">Interest rate <span class="hint">(%)</span></label>
            <input type="number" id="loan_int_rate" name="loan_int_rate" min="0" max="40" step="0.01" value="10.5" required>
          </div>
          <div>
            <label>Loan as % of income <span class="hint">(auto-calculated)</span></label>
            <div class="derived" id="pct-income">0.17 (17%)</div>
          </div>
        </div>
      </fieldset>

      <fieldset>
        <legend>Credit History</legend>
        <div class="grid">
          <div>
            <label for="credit_score">Credit score <span class="hint">(300-850)</span></label>
            <input type="number" id="credit_score" name="credit_score" min="300" max="850" value="650" required>
          </div>
          <div>
            <label for="cb_person_cred_hist_length">Credit history length <span class="hint">(years)</span></label>
            <input type="number" id="cb_person_cred_hist_length" name="cb_person_cred_hist_length" min="0" max="80" value="6" required>
          </div>
          <div>
            <label for="previous_loan_defaults_on_file">Previous loan defaults on file?</label>
            <select id="previous_loan_defaults_on_file" name="previous_loan_defaults_on_file">
              {% for opt in categories.previous_loan_defaults_on_file %}<option>{{ opt }}</option>{% endfor %}
            </select>
          </div>
        </div>
      </fieldset>

      <button type="submit" id="submit-btn">Check Loan Eligibility</button>
    </form>

    <div id="result" aria-live="polite"></div>
  </div>
</main>

<footer>Predictions come from a machine-learning model and are for demonstration only, not financial advice.</footer>

<script>
  const form = document.getElementById("loan-form");
  const btn = document.getElementById("submit-btn");
  const resultEl = document.getElementById("result");
  const pctEl = document.getElementById("pct-income");

  function updatePct() {
    const income = parseFloat(form.person_income.value);
    const loan = parseFloat(form.loan_amnt.value);
    if (income > 0 && loan >= 0) {
      const r = Math.round((loan / income) * 100) / 100;
      pctEl.textContent = r.toFixed(2) + " (" + Math.round(r * 100) + "%)";
    } else {
      pctEl.textContent = "-";
    }
  }
  form.person_income.addEventListener("input", updatePct);
  form.loan_amnt.addEventListener("input", updatePct);
  updatePct();

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    btn.disabled = true;
    btn.textContent = "Checking...";
    try {
      const res = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(Object.fromEntries(new FormData(form).entries())),
      });
      const data = await res.json();
      resultEl.style.display = "block";

      if (!res.ok) {
        resultEl.innerHTML = '<div class="error"></div>';
        resultEl.firstChild.textContent = data.error || "Something went wrong.";
        return;
      }

      const approved = data.approved;
      const pct = (data.confidence * 100).toFixed(0);
      resultEl.innerHTML =
        '<div class="result-box ' + (approved ? "ok" : "bad") + '">' +
        "<h2>" + (approved ? "Loan likely APPROVED" : "Loan likely REJECTED") + "</h2>" +
        '<div class="bar"><span style="width:' + pct + '%"></span></div>' +
        "<p>Model confidence: <strong>" + pct + "%</strong></p>" +
        "</div>";
      resultEl.scrollIntoView({ behavior: "smooth", block: "nearest" });
    } catch (err) {
      resultEl.style.display = "block";
      resultEl.innerHTML = '<div class="error">Could not reach the server. Please try again.</div>';
    } finally {
      btn.disabled = false;
      btn.textContent = "Check Loan Eligibility";
    }
  });
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(PAGE, categories=CATEGORIES)


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or request.form.to_dict()
    try:
        features, _ = build_features(data)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    prediction = int(model.predict(features)[0])
    proba = model.predict_proba(features)[0]
    confidence = float(proba[list(model.classes_).index(prediction)])

    return jsonify(
        {
            "approved": prediction == 1,
            "prediction": prediction,
            "confidence": confidence,
        }
    )


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
