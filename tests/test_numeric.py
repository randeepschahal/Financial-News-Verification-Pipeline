"""Offline tests for numeric verification using fake XBRL companyfacts."""
from finverify.numeric_verify import verify_numeric

FACTS = {"facts": {"us-gaap": {
    "RevenueFromContractWithCustomerExcludingAssessedTax": {"units": {"USD": [
        # Q2 FY2024 10-Q: current quarter + prior-year comparative
        {"start": "2024-04-01", "end": "2024-06-29", "val": 85_800_000_000, "fy": 2024, "fp": "Q2",
         "form": "10-Q", "filed": "2024-08-02"},
        {"start": "2023-04-02", "end": "2023-07-01", "val": 81_800_000_000, "fy": 2024, "fp": "Q2",
         "form": "10-Q", "filed": "2024-08-02"},
    ]}},
    "EarningsPerShareDiluted": {"units": {"USD/shares": [
        {"start": "2024-04-01", "end": "2024-06-29", "val": 1.40, "fy": 2024, "fp": "Q2",
         "form": "10-Q", "filed": "2024-08-02"},
    ]}},
}}}


def claim(**kw):
    base = {"ticker": "TEST", "metric": "revenue", "fiscal_year": 2024, "fiscal_period": "Q2",
            "value_type": "level", "value": 85.8e9}
    base.update(kw)
    return base


def test_level_supported_with_rounding():
    assert verify_numeric(claim(value=86e9), FACTS, "2024-08-05")["label"] == "supported"


def test_level_contradicted():
    assert verify_numeric(claim(value=90e9), FACTS, "2024-08-05")["label"] == "contradicted"


def test_yoy_growth():
    # actual growth = 85.8/81.8 - 1 = 4.89%
    assert verify_numeric(claim(value_type="yoy_pct", value=5.0), FACTS, "2024-08-05")["label"] == "supported"
    assert verify_numeric(claim(value_type="yoy_pct", value=15.0), FACTS, "2024-08-05")["label"] == "contradicted"


def test_no_lookahead():
    # Article published before the 10-Q was filed -> evidence did not exist yet
    assert verify_numeric(claim(), FACTS, "2024-07-15")["label"] == "insufficient_evidence"


def test_eps():
    r = verify_numeric(claim(metric="eps_diluted", value=1.40), FACTS, "2024-08-05")
    assert r["label"] == "supported"
