"""Step 3a: verify numeric claims against XBRL facts.

Only facts *filed on or before the article date* are used, so the system never
"knows" numbers the journalist could not have known (no look-ahead leakage).
"""
from datetime import date, timedelta

from . import config

# Companies use different XBRL tags for the same concept; try in order.
METRIC_TAGS = {
    "revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues",
                "SalesRevenueNet", "RevenueFromContractWithCustomerIncludingAssessedTax"],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "operating_income": ["OperatingIncomeLoss"],
    "gross_profit": ["GrossProfit"],
    "eps_diluted": ["EarningsPerShareDiluted"],
    "eps_basic": ["EarningsPerShareBasic"],
    "total_assets": ["Assets"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue"],
    "operating_cash_flow": ["NetCashProvidedByUsedInOperatingActivities"],
}
INSTANT_METRICS = {"total_assets", "cash"}  # balance-sheet items have no duration


def _d(s: str) -> date:
    return date.fromisoformat(s)


def _facts_for(facts: dict, metric: str, cutoff: date) -> list[dict]:
    gaap = facts.get("facts", {}).get("us-gaap", {})
    for tag in METRIC_TAGS[metric]:
        if tag not in gaap:
            continue
        units = gaap[tag]["units"]
        rows = units.get("USD") or units.get("USD/shares") or []
        rows = [dict(r, tag=tag) for r in rows if _d(r["filed"]) <= cutoff]
        if rows:
            return rows
    return []


def _duration_ok(row: dict, period: str, metric: str) -> bool:
    if metric in INSTANT_METRICS:
        return "start" not in row
    if "start" not in row:
        return False
    days = (_d(row["end"]) - _d(row["start"])).days
    return 80 <= days <= 100 if period != "FY" else 350 <= days <= 380


def find_value(facts, metric, fiscal_year, fiscal_period, cutoff):
    """Return the fact row for the requested period, or None."""
    rows = [r for r in _facts_for(facts, metric, cutoff)
            if r.get("fy") == fiscal_year and r.get("fp") == fiscal_period
            and _duration_ok(r, fiscal_period, metric)]
    if not rows:
        return None
    # A filing also reports prior-year comparatives; the current period ends latest.
    latest_end = max(r["end"] for r in rows)
    rows = [r for r in rows if r["end"] == latest_end]
    return max(rows, key=lambda r: r["filed"])  # most recent (handles amendments)


def find_prior_year(facts, metric, target_row, period, cutoff):
    want = _d(target_row["end"]) - timedelta(days=365)
    rows = [r for r in _facts_for(facts, metric, cutoff)
            if _duration_ok(r, period, metric)
            and abs((_d(r["end"]) - want).days) <= 15]
    return max(rows, key=lambda r: r["filed"]) if rows else None


def verify_numeric(numeric: dict, facts: dict, published: str) -> dict:
    cutoff = _d(published)
    metric = numeric.get("metric")
    period = numeric.get("fiscal_period")
    fy = numeric.get("fiscal_year")
    claimed = numeric.get("value")
    out = {"label": "insufficient_evidence", "method": "xbrl", "evidence": None, "note": ""}

    if metric not in METRIC_TAGS or claimed is None or fy is None:
        out["note"] = "claim could not be mapped to a supported metric/period"
        return out
    if period == "Q4" and metric not in INSTANT_METRICS:
        out["note"] = "Q4 is usually reported only inside FY totals; not handled yet"
        return out

    row = find_value(facts, metric, int(fy), period, cutoff)
    if row is None:
        out["note"] = f"no {metric} fact for FY{fy} {period} filed by {published}"
        return out

    if numeric.get("value_type") == "yoy_pct":
        prior = find_prior_year(facts, metric, row, period, cutoff)
        if prior is None or prior["val"] == 0:
            out["note"] = "prior-year comparative not found"
            return out
        actual = (row["val"] - prior["val"]) / abs(prior["val"]) * 100
        ok = abs(actual - float(claimed)) <= config.ABS_TOL_PCT
        evidence = {"current": row, "prior": prior, "actual_pct": round(actual, 2)}
    else:
        actual = row["val"]
        ok = abs(actual - float(claimed)) <= config.REL_TOL_VALUE * max(abs(actual), 1e-9)
        evidence = {"current": row, "actual_value": actual}

    out.update(label="supported" if ok else "contradicted", evidence=evidence,
               note=f"claimed {claimed} vs actual {round(actual, 4)} ({row['tag']}, form {row['form']}, filed {row['filed']})")
    return out
