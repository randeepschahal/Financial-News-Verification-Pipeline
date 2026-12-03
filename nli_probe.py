from finverify.nli_verify import nli_scores

p = "Apple's board of directors has authorized an additional program to repurchase up to $110 billion of the Company's common stock and declared a quarterly dividend of $0.25 per share."
dated = "Apple press release (2024-05-02): " + p

tests = {
    "original claim":         (p,     "Apple's board authorized a $110 billion share buyback earlier in 2024."),
    "no date":                (p,     "Apple's board authorized a $110 billion share buyback."),
    "no date, 'up to'":       (p,     "Apple's board authorized a share buyback of up to $110 billion."),
    "dated premise":          (dated, "Apple's board authorized a $110 billion share buyback earlier in 2024."),
    "wrong year":     (dated, "Apple's board authorized a $110 billion share buyback earlier in 2023."),
    "wrong amount":   (dated, "Apple's board authorized a $90 billion share buyback earlier in 2024."),
}
for name, (prem, hyp) in tests.items():
    s = nli_scores(prem, hyp)
    print(f"{name:<20} entail={s['entailment']:.3f}  neutral={s['neutral']:.3f}  contra={s['contradiction']:.3f}")