"""Synthetic telecom-style customer data with a known churn mechanism.

The data is generated, not real: churn follows a logistic model of the features plus noise, so
results show whether the *workflow* works, not how a real telco behaves.
"""
import numpy as np
import pandas as pd

NUMERIC = ["age", "tenure_months", "monthly_charges", "support_calls_6m", "late_payments_12m",
           "num_services"]
CATEGORICAL = ["contract", "internet_service", "payment_method", "paperless_billing", "has_partner"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "churned"


def generate(n=20000, seed=0, drift=0.0):
    """Create n customers. `drift` > 0 shifts the population (used to demo drift monitoring):
    younger customers, higher charges, more support calls."""
    rng = np.random.default_rng(seed)
    age = np.clip(rng.normal(44 - 8 * drift, 14, n), 18, 85).round()
    contract = rng.choice(["month-to-month", "one-year", "two-year"], n, p=[0.55, 0.25, 0.20])
    internet = rng.choice(["fiber", "dsl", "none"], n, p=[0.42, 0.38, 0.20])
    tenure = np.where(contract == "month-to-month", rng.gamma(2.0, 9, n),
                      rng.gamma(4.0, 12, n)).clip(1, 72).round()
    base = np.select([internet == "fiber", internet == "dsl"], [78, 55], 25)
    monthly = (base + rng.normal(0, 9, n) + 12 * drift).clip(15, 140).round(2)
    pay = rng.choice(["electronic-check", "card", "bank-transfer", "mailed-check"], n,
                     p=[0.34, 0.26, 0.24, 0.16])
    paperless = rng.choice(["yes", "no"], n, p=[0.6, 0.4])
    partner = rng.choice(["yes", "no"], n, p=[0.48, 0.52])
    calls = rng.poisson(1.2 + 0.7 * (internet == "fiber") + 1.0 * drift, n)
    late = rng.poisson(0.5 + 0.8 * (pay == "electronic-check"), n)
    services = np.clip(rng.poisson(2.5, n) + (internet != "none"), 0, 8)

    z = (-1.5
         + 1.1 * (contract == "month-to-month") - 1.0 * (contract == "two-year")
         - 0.035 * tenure + 0.018 * (monthly - 60)
         + 0.35 * calls + 0.25 * late
         + 0.45 * (pay == "electronic-check") + 0.25 * (paperless == "yes")
         - 0.30 * (partner == "yes") - 0.012 * (age - 44) - 0.10 * services
         + rng.normal(0, 0.8, n))
    churn = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)

    df = pd.DataFrame({
        "age": age, "tenure_months": tenure, "monthly_charges": monthly,
        "support_calls_6m": calls, "late_payments_12m": late, "num_services": services,
        "contract": contract, "internet_service": internet, "payment_method": pay,
        "paperless_billing": paperless, "has_partner": partner, TARGET: churn})
    # realistic messiness: a few missing values
    for col, rate in [("age", 0.02), ("monthly_charges", 0.01), ("payment_method", 0.01)]:
        df.loc[rng.random(n) < rate, col] = np.nan
    return df
