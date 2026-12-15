import pandas as pd

LINEAGE = "Lineage"
GENERATION = "Generation"


def add_lineage_generation_columns(data: pd.DataFrame,
                                   index_column="cell_index", mother_column="m_cell_index",
                                   mother_placeholder=-1):
    """
    Add a Lineage and Generation columns to a cellular dataframe.
    The Dataframe IS ASSUMED TO BE IN CHRONOLOGICAL ORDER - daughters never appear before mothers.

    Example:
    cell_index      mother_cell_index   ...
    1               0
    2               1
    3               1
    20              19

    Will turn into
    cell_index      mother_cell_index   ...     Lineage     Generation
    1               0                           0           1
    2               1                           0           2
    3               1                           0           2
    20              19                          1           1

    :param data: Dataframe representing cell lineages, where mother-daughter relations are given via mother_column.
    :param index_column: column holding cell index
    :param mother_column: column holding mother cell index
    :param mother_placeholder: sentinel mother value marking a cell with no tracked mother; each occurrence starts
        its own lineage rooted at that cell, rather than being merged into one shared lineage.
    :return: A labeled dataframe, as described
    """
    lineage_dict = {}  # lineage_dict[cell_index] = cell lineage
    generation_dict = {}  # generation_dict[cell_index] = cell generation

    num_lineages = 0

    for i, row in data.iterrows():
        cell = row[index_column]
        mother = row[mother_column]

        if mother not in lineage_dict:  # First Cell in lineage: create the lineage
            # Handling placeholder value - start the lineage from the current cell, not the mother.
            if mother == mother_placeholder:
                mother = cell
            generation_dict[mother] = 0
            lineage_dict[mother] = num_lineages
            num_lineages += 1

        generation_dict[cell] = generation_dict[mother] + 1
        lineage_dict[cell] = lineage_dict[mother]

    new_data = data.copy()
    new_data[LINEAGE] = new_data[index_column].map(lineage_dict)
    new_data[GENERATION] = new_data[index_column].map(generation_dict)
    return new_data


def keep_long_linear_lineages(data: pd.DataFrame, index_column="cell_index", mother_column="m_cell_index",
                               mother_placeholder=-1, tie_break="first"):
    """
    Keeping only longest linear branches of each lineage in df.
    For example, if the df contains the following lineage:
        a -> b
        \_-> c --> d
    Then only a-->c-->d will be kept in the output.

    :param data: a dataframe representing cell lineages
    :param index_column: column holding cell index
    :param mother_column: column holding mother cell index
    :param mother_placeholder: sentinel mother value marking a cell with no tracked mother (see
        add_lineage_generation_columns)
    :param tie_break: when a lineage has more than one branch reaching the same (maximal) generation,
        "first" keeps the branch whose tip appears first in `data`'s row order (matches pandas'
        Series.idxmax, the original/default behavior); "last" keeps the other branch instead.
    :return: A filtered dataframe as described, with an additional "Generation" and "Lineage" column
    """
    if tie_break not in ("first", "last"):
        raise ValueError(f"tie_break must be 'first' or 'last', got {tie_break!r}")

    # Adding lineage & generation columns
    df_lineage_labeled = add_lineage_generation_columns(data, index_column, mother_column, mother_placeholder)
    # Setting cell index to column for simplicity
    df_lineage_labeled = df_lineage_labeled.set_index(index_column)

    lineages = df_lineage_labeled[LINEAGE].unique()
    keep_indices = []
    for lineage in lineages:

        lineage_df = df_lineage_labeled[df_lineage_labeled[LINEAGE] == lineage]
        if tie_break == "first":
            last_cell = lineage_df[GENERATION].idxmax()
        else:
            max_generation = lineage_df[GENERATION].max()
            last_cell = lineage_df.index[lineage_df[GENERATION] == max_generation][-1]
        generation = lineage_df.at[last_cell,GENERATION]

        current_cell_index = last_cell
        while generation > 0:
            keep_indices.append(current_cell_index)
            current_cell_index = lineage_df.at[current_cell_index,mother_column]
            generation -= 1

    # Keep only longest linear lines in lineage
    filtered_df = df_lineage_labeled.loc[keep_indices]
    return filtered_df.reset_index()


def filter_short_lineages(lineages_df, min_lin_length=2):
    """
    remove all rows that belong to a
    :param lineages_df: a df with a "Lineage" column, typically output of keep_long_linear_lineages
    :param min_lin_length: minimal kept lineage length
    :return: a filtered dataframe
    """
    return lineages_df.groupby("Lineage").filter(lambda group: len(group) >= min_lin_length)