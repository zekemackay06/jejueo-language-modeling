import os
from os import path
import pandas as pd


def load():
    """
    Load necessary datasets (train, dev, test) from HuggingFace
    """
    os.chdir("src")

    datasets = ["train", "test", "dev"]
    data_strs = []

    if not path.exists("data"):
        os.mkdir("data")
    for file in datasets:
        if not path.exists(path.join("data", f"je.{file}")):
            data_df = pd.read_parquet(
                "hf://datasets/mickeyshoes/jejueo_interview_transcripts/data/{}-00000-of-00001.parquet".format(
                    file
                )
            )
            str_data = "\n".join(list(data_df["je"]))
            data_strs.append(str_data)
            with open(path.join("data", f"je.{file}"), "w", encoding="utf-8") as f:
                f.write(str_data)
        else:
            with open(path.join("data", f"je.{file}"), "r", encoding="utf-8") as f:
                data_strs.append(f.read())

    return data_strs
