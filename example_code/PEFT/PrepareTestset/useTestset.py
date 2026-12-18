import pandas as pd
from datasets import Dataset
from PrepareModel.useModel import trainer,tokenize

"""
This module handles the preparation of test data for model evaluation.
It loads test data from a CSV file, converts business activity descriptions
into text inputs, creates a Hugging Face Dataset, tokenizes the input data,
and formats it as PyTorch tensors for model inference.
"""

def prepare_test_set(test_set_path: str):
    """
    Loads test data from a CSV file and prepares it for model evaluation.
    Converts business activity descriptions into text inputs, creates a
    Hugging Face Dataset, tokenizes the data, and formats it as PyTorch tensors.

    Returns:
        A tokenized Hugging Face Dataset ready for model evaluation.
    """
    df_test = pd.read_csv(test_set_path)
    df_test["text"] = df_test["opis"].astype(str)
    test_dataset = Dataset.from_pandas(df_test[["text", "labels"]])

    test_dataset = test_dataset.map(
        tokenize,
        batched=True,
        remove_columns=["text"]
    )
    test_dataset.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "labels"]
    )
    return test_dataset