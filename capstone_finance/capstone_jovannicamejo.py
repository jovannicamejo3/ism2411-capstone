# ISM2411 Capstone — Small-Business Loan Portfolio Analysis
# Author: Jovanni Camejo
# Date:   December 2026
#
# BUSINESS QUESTIONS 
# 1. In what businesses do defaults happen the most, and in which businesses will banks ultimately suffer financial losses on their lending? 
# 2. How well does a borrowers credit score indicate if they will default, and at what point should the lender have to stop approving them? 
# 3. Are the increased risks of higher interest rates offset by the additional income from those higher interest rate loans, or will lenders end up losing money on high-interest rate loans? 
# 4. What is the most profitable area of Florida as measured by profit per dollar loaned?

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

os.makedirs("charts", exist_ok=True)
sns.set_theme(style="whitegrid")

# ── 1. LOAD ───────────────────────────────────────────────────
DATA_FILE = "data/capstone_finance.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

# ── 2. CLEAN ──────────────────────────────────────────────────
# Document every decision with a comment explaining WHY.

# Standardize column names
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Remove exact duplicate rows first
# Reason: each loan should be counted once; a copied row would double its profit or loss
df = df.drop_duplicates()

# Parse application_date
# Reason: most dates are YYYY-MM-DD, but some were typed as 03/14/2025 or "March 14 2025".
# I try each format in turn so real dates are rescued, and junk (TBD, pending, 00/00/0000,
# 2025-13-01, 2025-02-30) becomes NaT. I keep those rows because the loan itself is real;
# they are only left out of the monthly analysis.
raw_dates = df["application_date"].str.strip()
parsed = pd.to_datetime(raw_dates, format="%Y-%m-%d", errors="coerce")
parsed = parsed.fillna(pd.to_datetime(raw_dates, format="%m/%d/%Y", errors="coerce"))
parsed = parsed.fillna(pd.to_datetime(raw_dates, format="%B %d %Y", errors="coerce"))
df["application_date"] = parsed
print("Dates that could not be parsed:", df["application_date"].isna().sum())

# Fix loan_amount and profit: strip "$" and ",", convert to float
# Reason: money stored as text can't be summed or averaged
for col in ["loan_amount", "profit"]:
    df[col] = df[col].str.replace("$", "", regex=False)
    df[col] = df[col].str.replace(",", "", regex=False).astype(float)

# Keep negative profit values
# Reason: a negative profit is the money the bank lost on a defaulted loan.
# Dropping them would hide every loss and make the portfolio look far better than it is.
print("Loans with a loss (negative profit):", (df["profit"] < 0).sum())

# Remove impossible values that describe() reveals
# Reason: 9999 employees at a small business is a placeholder someone typed, not a real count.
# 0 employees is kept, since an owner-only business is a real borrower.
df = df[df["employees"] != 9999]

# Fill missing region with "Unknown"
# Reason: the loan is still real and its profit counts toward the portfolio; I only lose where it was
df["region"] = df["region"].fillna("Unknown")

# Leave missing credit_score as blank
# Reason: about 2% are missing. Filling with the median would put fake borrowers in the middle
# credit band and blur Question 2, so those loans are only left out of the credit-score analysis.
print("Missing credit scores:", df["credit_score"].isna().sum())

# Fix industry typos: case and spaces first, then the misspellings
# that value_counts() shows
df["industry"] = df["industry"].str.strip().str.title()
print(df["industry"].value_counts())
df["industry"] = df["industry"].replace(
    {"Resturants": "Restaurants", "Constrction": "Construction"}
)

print("Clean shape:", df.shape)

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
df["defaulted"] = (df["loan_status"] == "Default").astype(int)
df["month"] = df["application_date"].dt.month
df["quarter"] = df["application_date"].dt.quarter
df["credit_band"] = pd.cut(
    df["credit_score"],
    bins=[0, 619, 679, 739, 900],
    labels=["Below 620", "620-679", "680-739", "740+"],
)
df["rate_band"] = pd.cut(
    df["interest_rate"],
    bins=[0, 7.99, 9.99, 11.99, 13.99, 20],
    labels=["Under 8%", "8-9.99%", "10-11.99%", "12-13.99%", "14%+"],
)

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nLoans by status:")
print(df["loan_status"].value_counts())
print("\nTotal lent: ${:,.0f}   Total profit: {}${:,.0f}".format(
    df["loan_amount"].sum(), "-" if df["profit"].sum() < 0 else "", abs(df["profit"].sum())))
print("Overall default rate: {:.1%}".format(df["defaulted"].mean()))

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Which industries default the most, and which ones actually lose the bank money overall?
q1 = df.groupby("industry").agg(
    loans=("loan_id", "count"),
    default_rate=("defaulted", "mean"),
    total_profit=("profit", "sum"),
).sort_values("total_profit")
print("\nQ1 - Industry results:")
print(q1)

plt.figure(figsize=(9, 5))
colors = ["#c0392b" if p < 0 else "#2e86c1" for p in q1["total_profit"]]
plt.barh(q1.index, q1["total_profit"] / 1000, color=colors)
plt.axvline(0, color="black", linewidth=0.8)
plt.title("Total Profit by Industry (red = net loss)")
plt.xlabel("Total profit (\\$ thousands)")
plt.ylabel("Industry")
plt.tight_layout()
plt.savefig("charts/q1_profit_by_industry.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Restaurants lost $4.6M with a 19.8% default rate, more than the whole portfolio's $1.14M net loss.
worst = q1.index[0]
print("Q1 finding: {} lost ${:,.0f} overall with a {:.1%} default rate.".format(
    worst, abs(q1.loc[worst, "total_profit"]), q1.loc[worst, "default_rate"]))
print("Without {} loans, the portfolio would have earned ${:,.0f} instead.".format(
    worst, df.loc[df["industry"] != worst, "profit"].sum()))

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# How strongly does a borrower's credit score predict default, and where should the cutoff be?
q2 = df.dropna(subset=["credit_band"]).groupby("credit_band", observed=True).agg(
    loans=("loan_id", "count"),
    default_rate=("defaulted", "mean"),
    total_profit=("profit", "sum"),
    avg_profit=("profit", "mean"),
)
print("\nQ2 - Credit band results:")
print(q2)

plt.figure(figsize=(8, 5))
plt.bar(q2.index.astype(str), q2["default_rate"] * 100, color="#2e86c1")
for i, v in enumerate(q2["default_rate"] * 100):
    plt.text(i, v + 0.5, "{:.1f}%".format(v), ha="center")
plt.ylim(0, q2["default_rate"].max() * 100 + 4)
plt.title("Default Rate by Borrower Credit Score")
plt.xlabel("Credit score band")
plt.ylabel("Default rate (%)")
plt.tight_layout()
plt.savefig("charts/q2_default_by_credit.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: borrowers below 620 default at 26.6% vs 3.4% for 740+, and that band alone lost $3.26M.
print("Q2 finding: below-620 borrowers default at {:.1%} vs {:.1%} for 740+.".format(
    q2.loc["Below 620", "default_rate"], q2.loc["740+", "default_rate"]))
print("Turning down every applicant below 620 would have avoided ${:,.0f} in net losses.".format(
    abs(q2.loc["Below 620", "total_profit"])))

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Do higher interest rates make up for the extra risk, or do high-rate loans lose money?
q3 = df.groupby("rate_band", observed=True).agg(
    loans=("loan_id", "count"),
    default_rate=("defaulted", "mean"),
    total_lent=("loan_amount", "sum"),
    total_profit=("profit", "sum"),
)
q3["profit_per_100_lent"] = q3["total_profit"] / q3["total_lent"] * 100
print("\nQ3 - Interest rate results:")
print(q3)

fig, ax1 = plt.subplots(figsize=(9, 5))
ax1.bar(q3.index.astype(str), q3["profit_per_100_lent"], color="#2e86c1")
ax1.axhline(0, color="black", linewidth=0.8)
ax1.set_xlabel("Interest rate band")
ax1.set_ylabel("Profit per \\$100 lent (\\$)")
ax2 = ax1.twinx()
ax2.plot(q3.index.astype(str), q3["default_rate"] * 100, color="#c0392b", marker="o")
ax2.set_ylabel("Default rate (%, red line)")
ax2.grid(False)
plt.title("Profit per \\$100 Lent vs. Default Rate by Interest Rate")
plt.tight_layout()
plt.savefig("charts/q3_rate_vs_profit.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: loans under 8% earn $2.20 per $100 lent, while 14%+ loans lose $6.72, so higher rates do not cover the risk.
print("Q3 finding: loans under 8% earn ${:.2f} per $100 lent, while 14%+ loans lose ${:.2f} per $100.".format(
    q3["profit_per_100_lent"].iloc[0], abs(q3["profit_per_100_lent"].iloc[-1])))

# ── 8. BUSINESS QUESTION 4 ────────────────────────────────────
# Which Florida region is the most profitable per dollar lent?
q4 = df[df["region"] != "Unknown"].groupby("region").agg(
    loans=("loan_id", "count"),
    default_rate=("defaulted", "mean"),
    total_lent=("loan_amount", "sum"),
    total_profit=("profit", "sum"),
)
q4["profit_per_100_lent"] = q4["total_profit"] / q4["total_lent"] * 100
q4 = q4.sort_values("profit_per_100_lent", ascending=False)
print("\nQ4 - Region results:")
print(q4)

plt.figure(figsize=(8, 5))
plt.bar(q4.index, q4["profit_per_100_lent"], color="#2e86c1")
plt.axhline(0, color="black", linewidth=0.8)
plt.title("Profit per \\$100 Lent by Florida Region")
plt.xlabel("Region")
plt.ylabel("Profit per \\$100 lent (\\$)")
plt.tight_layout()
plt.savefig("charts/q4_profit_by_region.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: region barely matters; the best (Tampa Bay, +$0.23) and worst (Central Florida, -$0.54) are under $1 apart per $100.
print("Q4 finding: {} earns ${:.2f} per $100 lent while {} loses ${:.2f}; a gap under $1, much smaller than the industry and credit gaps.".format(
    q4.index[0], q4["profit_per_100_lent"].iloc[0], q4.index[-1], abs(q4["profit_per_100_lent"].iloc[-1])))

# ── 9. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")
