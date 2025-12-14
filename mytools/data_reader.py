import pandas as pd

# Dictionary to transform raw data names into work names
COLUMN_DICT = {
    "CCLnr": "cell_index",
    "MCellCCLnr": "m_cell_index",
    "Lbirth": "Lb",
    "LcAuto": "Lc",
    "Ldiv": "Ld",
}


def from_text_file(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    columns = [col for col in COLUMN_DICT.keys() if col in df.columns]
    df = df[columns]
    df = df.rename(columns=COLUMN_DICT)
    df = df.set_index("cell_index")
    return df


def add_mother_data(df: pd.DataFrame, filter_nans=False) -> pd.DataFrame:
    df = df.merge(
        df[["Lb", "Lc", "Ld"]],
        how="left",
        left_on="m_cell_index",
        right_index=True,
        suffixes=("", "_mother")
    )

    if filter_nans:
        df = df.dropna(how="any")

    # Reorder columns so that they appear by chronological order
    new_columns = [col for col in df.columns if col.endswith("_mother")]
    old_columns = [col for col in df.columns if not col.endswith("_mother")]
    df = df[new_columns + old_columns]

    # Get rid of the redundant index - we already got the mother data we need
    df = df.drop(columns="m_cell_index")

    return df
