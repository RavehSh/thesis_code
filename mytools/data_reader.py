import pandas as pd

# region constants
LB = "Lb"
LC = "Lc"
LD = "Ld"
LI = "Li"
LN = "Ln"
LI1, LI2, LI3 = "Li1", "Li2", "Li3"
INDEX = "cell_index"
MOTHER_INDEX = "m_cell_index"
GR = "growth_rate"
# endregion

# Standard_Name: [possible names in input] - updated regularly.
SOURCE_DICT = {
    INDEX: ["CCLnr", "cell_index"],
    MOTHER_INDEX: ["MCellCCLnr", "MotherCCLnr", "m_cell_index"],
    LB: ["Lb", "Lbirth", "Vb"],
    LC: ["Lc", "LcAuto", "Vc"],
    LD: ["Ld", "Ldiv", "Vd"],
    LN: ["Ln", "Vn"],
    GR: ["mu"]
}
BASIC_LI_LIST = ["Li", "Vi", "Lri"]
LI_SOURCE_DICT = {f"{LI}{i}": [f"{item}{i}" for item in BASIC_LI_LIST] +
                              [f"{item}_{i}" for item in BASIC_LI_LIST] for i in range(1, 4)}
SOURCE_DICT.update(LI_SOURCE_DICT)

# Dictionary to transform raw data names into work names
COLUMN_DICT = {item: name for name, lst in SOURCE_DICT.items() for item in lst}


def rename_df_cols(df: pd.DataFrame) -> pd.DataFrame:
    columns = [col for col in COLUMN_DICT.keys() if col in df.columns]
    df = df[columns]
    df = df.rename(columns=COLUMN_DICT)
    return df


def from_file(path: str, sheet_name=None, sep="\t", set_index=True) -> pd.DataFrame:
    if path.endswith(".csv") or path.endswith(".txt"):
        df = pd.read_csv(path, sep=sep)
    elif path.endswith(".xlsx"):
        df = pd.read_excel(path, sheet_name=sheet_name)
    else:
        raise ValueError(f"Unsupported file format: {path}")

    df = rename_df_cols(df)

    if set_index:
        df = df.set_index(INDEX)

    return df


def add_mother_data(df: pd.DataFrame, mother_columns=None, filter_missing_mother=False) -> pd.DataFrame:
    mother_columns = mother_columns or [LB, LC, LD, LI1]
    df = df.merge(
        df[mother_columns],
        how="left",
        left_on=MOTHER_INDEX,
        right_index=True,
        suffixes=("", "_mother")
    )

    if filter_missing_mother:
        df = df.dropna(subset=[mother_columns[0]+"_mother"])

    # Reorder columns so that they appear by chronological order
    new_columns = [col for col in df.columns if col.endswith("_mother")]
    old_columns = [col for col in df.columns if not col.endswith("_mother")]
    df = df[new_columns + old_columns]

    # Get rid of the redundant index - we already got the mother data we need
    df = df.drop(columns=MOTHER_INDEX)

    return df
