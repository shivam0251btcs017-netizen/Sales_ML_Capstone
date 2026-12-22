import pandas as pd

from src.preprocessing import clean_dataset


def test_prediction_cleaning_can_preserve_duplicate_rows():
    raw = pd.DataFrame(
        {
            "deal_won": ["Won", "Won"],
            "final_deal_revenue": [100, 100],
            "deal_amount_quoted": [100, 100],
        }
    )

    prediction_rows, audit = clean_dataset(raw, drop_duplicates=False)
    training_rows, _ = clean_dataset(raw)

    assert len(prediction_rows) == len(raw)
    assert audit["duplicate_rows"] == 1
    assert len(training_rows) == 1
