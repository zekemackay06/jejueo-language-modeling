import matplotlib.pyplot as plt
import pandas as pd
from os import path
import os

if __name__ == "__main__":
    os.chdir("src")
    if not path.exists("plots"):
        os.mkdir("plots")

    with open(path.join("results", "tokenizer_results.csv"), "r") as f:
        token_df = pd.read_csv(f)

    ax = token_df.plot(x="model", y=["bpe", "word", "rareword"], kind="bar", rot=0)
    plt.xlabel("Model")
    plt.ylabel("Perplexity")
    plt.title("Performance of Differing Tokenization Algorithms")
    plt.savefig(path.join("plots", "tokenizer_plot.png"))

    with open(path.join("results", "interpolation_results.csv"), "r") as f:
        interpolation_df = pd.read_csv(f)

    with open(path.join("results", "witten_bell_results.csv"), "r") as f:
        w_b_df = pd.read_csv(f)

    ax = w_b_df.plot(x="Model", y=["Base", "Witten-Bell"], kind="bar", rot=0)
    plt.xlabel("N-Gram Model")
    plt.ylabel("Perplexity")
    plt.title("Performance of Witten-Bell Discounting")
    plt.savefig(path.join("plots", "wb_plot.png"))
