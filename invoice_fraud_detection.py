"""
=============================================================
  Automated Invoice Matching & Fraud Detection System
  Data Science Internship Project
=============================================================
  Tools: Python, NumPy, Pandas
  Author: Data Science Intern
"""

import numpy as np
import pandas as pd
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────

def load_data(filepath="invoice_data.xlsx"):
    xl = pd.read_excel(filepath, sheet_name=None)
    invoices = xl["Invoices"]
    purchase_orders = xl["Purchase_Orders"]
    vendors = xl["Vendors"]
    print(f"[✓] Loaded  →  Invoices: {len(invoices)} | POs: {len(purchase_orders)} | Vendors: {len(vendors)}")
    return invoices, purchase_orders, vendors


# ─────────────────────────────────────────────
# 2. DATA CLEANING & PREPROCESSING
# ─────────────────────────────────────────────

def preprocess(invoices, purchase_orders, vendors):
    # Normalise column names: replace spaces with underscores
    invoices.columns        = invoices.columns.str.replace(" ", "_")
    purchase_orders.columns = purchase_orders.columns.str.replace(" ", "_")
    vendors.columns         = vendors.columns.str.replace(" ", "_")

    # Standardise column types
    for df in [invoices, purchase_orders]:
        df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")
        df["Date"]   = pd.to_datetime(df["Date"],   errors="coerce")

    invoices.dropna(subset=["Invoice_ID", "Amount", "Vendor_ID"], inplace=True)
    purchase_orders.dropna(subset=["PO_ID", "Amount", "Vendor_ID"], inplace=True)

    # Merge vendor info into invoices
    invoices = invoices.merge(vendors[["Vendor_ID", "Vendor_Name", "Risk_Level"]],
                              on="Vendor_ID", how="left")
    print("[✓] Preprocessing complete")
    return invoices, purchase_orders


# ─────────────────────────────────────────────
# 3. INVOICE ↔ PURCHASE ORDER MATCHING
# ─────────────────────────────────────────────

TOLERANCE = 0.01          # 1 % amount tolerance
DATE_WINDOW_DAYS = 30     # invoices within 30 days of PO

def match_invoices_to_pos(invoices, purchase_orders):
    results = []

    for _, inv in invoices.iterrows():
        # Filter POs by same vendor
        candidates = purchase_orders[
            purchase_orders["Vendor_ID"] == inv["Vendor_ID"]
        ].copy()

        if candidates.empty:
            results.append({**inv, "Match_Status": "No PO Found",
                             "Matched_PO_ID": None, "Amount_Diff": None})
            continue

        # Amount tolerance check
        candidates["Amt_Diff"] = np.abs(candidates["Amount"] - inv["Amount"])
        candidates["Pct_Diff"] = candidates["Amt_Diff"] / (candidates["Amount"] + 1e-9)
        amount_match = candidates[candidates["Pct_Diff"] <= TOLERANCE]

        if amount_match.empty:
            results.append({**inv, "Match_Status": "Amount Mismatch",
                             "Matched_PO_ID": None,
                             "Amount_Diff": candidates["Amt_Diff"].min()})
            continue

        # Date proximity check
        if pd.notna(inv["Date"]):
            amount_match = amount_match.copy()
            amount_match["Date_Diff"] = np.abs(
                (amount_match["Date"] - inv["Date"]).dt.days
            )
            date_match = amount_match[amount_match["Date_Diff"] <= DATE_WINDOW_DAYS]
        else:
            date_match = amount_match

        if not date_match.empty:
            best = date_match.loc[date_match["Amt_Diff"].idxmin()]
            results.append({**inv, "Match_Status": "Matched",
                             "Matched_PO_ID": best["PO_ID"],
                             "Amount_Diff": best["Amt_Diff"]})
        else:
            results.append({**inv, "Match_Status": "Date Mismatch",
                             "Matched_PO_ID": None, "Amount_Diff": None})

    matched_df = pd.DataFrame(results)
    summary = matched_df["Match_Status"].value_counts()
    print("\n[Invoice Matching Summary]")
    print(summary.to_string())
    return matched_df


# ─────────────────────────────────────────────
# 4. FRAUD DETECTION — RULE-BASED FLAGS
# ─────────────────────────────────────────────

DUPLICATE_WINDOW_DAYS = 7
HIGH_AMOUNT_THRESHOLD = 50_000
ROUND_NUMBER_THRESHOLD = 1000   # amounts exactly divisible by this

def detect_fraud(matched_df):
    df = matched_df.copy()
    df["Fraud_Flags"] = ""
    df["Fraud_Score"] = 0

    # ── Flag 1: Duplicate Invoice (same vendor + same amount within 7 days) ──
    df_sorted = df.sort_values(["Vendor_ID", "Date"])
    for idx, row in df_sorted.iterrows():
        same_vendor = df_sorted[
            (df_sorted["Vendor_ID"] == row["Vendor_ID"]) &
            (df_sorted.index != idx) &
            (np.abs((df_sorted["Date"] - row["Date"]).dt.days) <= DUPLICATE_WINDOW_DAYS) &
            (np.abs(df_sorted["Amount"] - row["Amount"]) < 0.01)
        ]
        if not same_vendor.empty:
            df.at[idx, "Fraud_Flags"] += "DUPLICATE;"
            df.at[idx, "Fraud_Score"] += 40

    # ── Flag 2: No Matching PO ──
    no_po = df["Match_Status"].isin(["No PO Found", "Amount Mismatch"])
    df.loc[no_po, "Fraud_Flags"] += "NO_PO_MATCH;"
    df.loc[no_po, "Fraud_Score"] += 25

    # ── Flag 3: High-Risk Vendor ──
    high_risk = df["Risk_Level"] == "High"
    df.loc[high_risk, "Fraud_Flags"] += "HIGH_RISK_VENDOR;"
    df.loc[high_risk, "Fraud_Score"] += 20

    # ── Flag 4: Unusually High Amount ──
    high_amt = df["Amount"] > HIGH_AMOUNT_THRESHOLD
    df.loc[high_amt, "Fraud_Flags"] += "HIGH_AMOUNT;"
    df.loc[high_amt, "Fraud_Score"] += 15

    # ── Flag 5: Suspicious Round Numbers ──
    round_num = (df["Amount"] % ROUND_NUMBER_THRESHOLD == 0) & (df["Amount"] > 0)
    df.loc[round_num, "Fraud_Flags"] += "ROUND_NUMBER;"
    df.loc[round_num, "Fraud_Score"] += 10

    # ── Flag 6: Weekend / Holiday Invoice Date ──
    if "Date" in df.columns:
        weekend = df["Date"].dt.dayofweek >= 5
        df.loc[weekend, "Fraud_Flags"] += "WEEKEND_DATE;"
        df.loc[weekend, "Fraud_Score"] += 10

    # ── Classify Risk ──
    df["Risk_Category"] = pd.cut(
        df["Fraud_Score"],
        bins=[-1, 0, 29, 59, 200],
        labels=["Clean", "Low Risk", "Medium Risk", "High Risk"]
    )

    # Clean up flag strings
    df["Fraud_Flags"] = df["Fraud_Flags"].str.rstrip(";").replace("", "NONE")

    high_risk_invoices = df[df["Risk_Category"] == "High Risk"]
    print(f"\n[✓] Fraud Detection Complete")
    print(f"    Total Invoices   : {len(df)}")
    print(f"    High Risk        : {len(high_risk_invoices)}")
    print(f"    Medium Risk      : {len(df[df['Risk_Category'] == 'Medium Risk'])}")
    print(f"    Clean            : {len(df[df['Risk_Category'] == 'Clean'])}")
    return df


# ─────────────────────────────────────────────
# 5. STATISTICAL ANALYSIS
# ─────────────────────────────────────────────

def statistical_analysis(df):
    print("\n" + "="*50)
    print("   STATISTICAL ANALYSIS")
    print("="*50)

    amounts = df["Amount"].dropna().values
    print(f"  Mean Amount    : ₹{np.mean(amounts):,.2f}")
    print(f"  Median Amount  : ₹{np.median(amounts):,.2f}")
    print(f"  Std Deviation  : ₹{np.std(amounts):,.2f}")
    print(f"  Min Amount     : ₹{np.min(amounts):,.2f}")
    print(f"  Max Amount     : ₹{np.max(amounts):,.2f}")

    # Z-score outlier detection
    z_scores = np.abs((amounts - np.mean(amounts)) / (np.std(amounts) + 1e-9))
    outlier_count = np.sum(z_scores > 3)
    print(f"  Outliers (Z>3) : {outlier_count}")

    # Matching rate
    match_rate = (df["Match_Status"] == "Matched").mean() * 100
    print(f"  PO Match Rate  : {match_rate:.1f}%")

    # Fraud rate
    fraud_rate = (df["Risk_Category"] == "High Risk").mean() * 100
    print(f"  High Risk Rate : {fraud_rate:.1f}%")

    # Top flagged vendors
    print("\n  Top 5 Vendors by Fraud Score:")
    top_vendors = (df.groupby("Vendor_ID")["Fraud_Score"]
                     .mean()
                     .sort_values(ascending=False)
                     .head(5))
    print(top_vendors.to_string())
    print("="*50)


# ─────────────────────────────────────────────
# 6. EXPORT RESULTS
# ─────────────────────────────────────────────

def export_results(df, out_path="invoice_fraud_results.xlsx"):
    cols = [
        "Invoice_ID", "Vendor_ID", "Vendor_Name", "Date", "Amount",
        "Match_Status", "Matched_PO_ID", "Amount_Diff",
        "Risk_Level", "Fraud_Score", "Risk_Category", "Fraud_Flags"
    ]
    cols = [c for c in cols if c in df.columns]

    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.utils import get_column_letter

    wb = Workbook()

    # ── Sheet 1: All Results ──
    ws = wb.active
    ws.title = "All Results"

    header_fill  = PatternFill("solid", start_color="1F3864")
    header_font  = Font(bold=True, color="FFFFFF", name="Arial", size=11)
    center_align = Alignment(horizontal="center", vertical="center", wrap_text=True)
    thin_border  = Border(
        left=Side(style="thin"), right=Side(style="thin"),
        top=Side(style="thin"), bottom=Side(style="thin")
    )
    risk_colors = {
        "High Risk":    "FF6B6B",
        "Medium Risk":  "FFD93D",
        "Low Risk":     "C8F7C5",
        "Clean":        "FFFFFF",
    }

    # Header row
    ws.row_dimensions[1].height = 30
    for ci, col in enumerate(cols, 1):
        cell = ws.cell(row=1, column=ci, value=col.replace("_", " "))
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = center_align
        cell.border = thin_border

    # Data rows
    for ri, (_, row) in enumerate(df[cols].iterrows(), 2):
        risk = str(row.get("Risk_Category", ""))
        bg_color = risk_colors.get(risk, "FFFFFF")
        fill = PatternFill("solid", start_color=bg_color)

        for ci, col in enumerate(cols, 1):
            val = row[col]
            if isinstance(val, (pd.Timestamp,)):
                val = val.strftime("%Y-%m-%d") if pd.notna(val) else ""
            cell = ws.cell(row=ri, column=ci, value=val)
            cell.fill = fill
            cell.border = thin_border
            cell.alignment = Alignment(horizontal="center", vertical="center")

    # Auto column width
    for ci, col in enumerate(cols, 1):
        max_len = max(
            len(str(col)),
            df[col].astype(str).str.len().max() if col in df.columns else 0
        )
        ws.column_dimensions[get_column_letter(ci)].width = min(max_len + 4, 30)

    # ── Sheet 2: High Risk Only ──
    ws2 = wb.create_sheet("High Risk Invoices")
    high_risk = df[df["Risk_Category"] == "High Risk"][cols]

    for ci, col in enumerate(cols, 1):
        cell = ws2.cell(row=1, column=ci, value=col.replace("_", " "))
        cell.font = header_font
        cell.fill = PatternFill("solid", start_color="C0392B")
        cell.alignment = center_align
        cell.border = thin_border

    for ri, (_, row) in enumerate(high_risk.iterrows(), 2):
        for ci, col in enumerate(cols, 1):
            val = row[col]
            if isinstance(val, pd.Timestamp):
                val = val.strftime("%Y-%m-%d") if pd.notna(val) else ""
            cell = ws2.cell(row=ri, column=ci, value=val)
            cell.fill = PatternFill("solid", start_color="FADBD8")
            cell.border = thin_border
            cell.alignment = Alignment(horizontal="center")

    for ci, col in enumerate(cols, 1):
        ws2.column_dimensions[get_column_letter(ci)].width = 22

    # ── Sheet 3: Summary Dashboard ──
    ws3 = wb.create_sheet("Summary Dashboard")
    ws3.column_dimensions["A"].width = 30
    ws3.column_dimensions["B"].width = 20

    summary_title = ws3.cell(row=1, column=1, value="Invoice Fraud Detection — Summary")
    summary_title.font = Font(bold=True, size=14, color="1F3864", name="Arial")
    ws3.merge_cells("A1:B1")

    summary_data = [
        ("Total Invoices",          len(df)),
        ("Matched to PO",           int((df["Match_Status"] == "Matched").sum())),
        ("Unmatched Invoices",       int((df["Match_Status"] != "Matched").sum())),
        ("High Risk Invoices",       int((df["Risk_Category"] == "High Risk").sum())),
        ("Medium Risk Invoices",     int((df["Risk_Category"] == "Medium Risk").sum())),
        ("Low Risk Invoices",        int((df["Risk_Category"] == "Low Risk").sum())),
        ("Clean Invoices",           int((df["Risk_Category"] == "Clean").sum())),
        ("PO Match Rate (%)",        round((df["Match_Status"] == "Matched").mean() * 100, 1)),
        ("High Risk Rate (%)",       round((df["Risk_Category"] == "High Risk").mean() * 100, 1)),
        ("Total Invoice Value",      round(df["Amount"].sum(), 2)),
        ("Avg Invoice Amount",       round(df["Amount"].mean(), 2)),
    ]

    for ri, (label, value) in enumerate(summary_data, 3):
        lbl_cell = ws3.cell(row=ri, column=1, value=label)
        val_cell = ws3.cell(row=ri, column=2, value=value)
        lbl_cell.font = Font(bold=True, name="Arial")
        val_cell.alignment = Alignment(horizontal="center")
        lbl_cell.border = thin_border
        val_cell.border = thin_border
        if ri % 2 == 0:
            for c in [lbl_cell, val_cell]:
                c.fill = PatternFill("solid", start_color="EBF5FB")

    wb.save(out_path)
    print(f"\n[✓] Results exported → {out_path}")


# ─────────────────────────────────────────────
# 7. MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "="*55)
    print("  Automated Invoice Matching & Fraud Detection")
    print("="*55 + "\n")

    invoices, purchase_orders, vendors = load_data("invoice_data.xlsx")
    invoices, purchase_orders = preprocess(invoices, purchase_orders, vendors)
    matched_df  = match_invoices_to_pos(invoices, purchase_orders)
    results_df  = detect_fraud(matched_df)
    statistical_analysis(results_df)
    export_results(results_df, "invoice_fraud_results.xlsx")

    print("\n[✓] Pipeline complete. Check invoice_fraud_results.xlsx\n")
