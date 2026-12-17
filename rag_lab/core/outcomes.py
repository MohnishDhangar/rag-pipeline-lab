"""Explicit outcomes, with read compatibility for historical experiments."""
ABSTAIN = "Insufficient retrieved evidence to answer this question."
UNVERIFIED = "I could not verify the generated answer from the retrieved evidence."


def status(row):
    recorded = row.get("generation_status")
    if recorded in ("answered", "abstained", "failed"):
        return recorded
    if row.get("error"):
        return "failed"
    if row.get("answer") in (ABSTAIN, UNVERIFIED):
        return "abstained"
    return "answered" if row.get("answer") and row.get("contexts") else "failed"


def answered(row):
    return (status(row) == "answered" and bool(row.get("answer") and row.get("contexts"))
            and row["answer"] not in (ABSTAIN, UNVERIFIED))
