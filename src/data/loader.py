import pandas as pd

def load_raw_data(path: str) -> pd.DataFrame:
    """
    Load raw Household Power Consumption dataset
    """
    df = pd.read_csv(
        path,
        sep=';',
        na_values='?',
        low_memory=False
    )

    # Create timestamp
    df['Timestamp'] = pd.to_datetime(
        df['Date'] + ' ' + df['Time'],
        format='%d/%m/%Y %H:%M:%S',
        errors='coerce'
    )

    return df