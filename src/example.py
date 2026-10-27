# src code goes in src/ folder

# functions adhere to typing e.g.:
def my_function(
    data: pd.DataFrame,
    file_path: Path,
) -> tuple[int, str]:
    """
    Example function to demonstrate type hints.
    """
    num_results = len(data)
    name_table = file_path.stem
    return num_results, name_table
