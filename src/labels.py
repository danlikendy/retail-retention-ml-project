"""Positive class is activity decline."""

DECLINE_LABEL = "Снизилась"
KEEP_LABEL = "Прежний уровень"


def decline_flag(series):
    """1 if purchase activity declined."""
    labels = series.astype("string").str.strip()
    if not labels.isin([DECLINE_LABEL, KEEP_LABEL]).all():
        raise ValueError("Missing or unknown activity label")
    return labels.eq(DECLINE_LABEL).astype(int)
