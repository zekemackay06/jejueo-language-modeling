import matplotlib.pyplot as plt
import pandas as pd
from os import path
import os
import numpy as np

if __name__ == "__main__":
    if not path.exists("plots"):
        os.mkdir("plots")

    # Bar plot of perplexity for each tokenization algorithm
    if path.exists(path.join("results", "tokenizer_results.csv")):
        print("Building Tokenization Plot")
        with open(path.join("results", "tokenizer_results.csv"), "r") as f:
            token_df = pd.read_csv(f)

        ax = token_df.plot(x="model", y=["bpe", "word", "rareword"], kind="bar", rot=0)
        plt.xlabel("Model")
        plt.ylabel("Perplexity")
        plt.title("Performance of Differing Tokenization Algorithms")
        plt.savefig(path.join("plots", "tokenizer_plot.png"))

    # Scatterplot of smoothing coefficient versus perplexity for each n
    if path.exists(path.join("results", "smoothing_results_scatter.csv")):
        print("Building Smoothing Plot")
        with open(path.join("results", "smoothing_results_scatter.csv"), "r") as f:
            smoothing_df = pd.read_csv(f, dtype={"n": str})
        colors = ["#440154", "#3b528b", "#21918c", "#5ec962", "#fde725"]
        ax = smoothing_df.plot.scatter(x="coef", y="perplexity", c="n")
        for i in ["1", "2", "3", "4", "5"]:
            z = np.polyfit(
                smoothing_df[smoothing_df["n"] == i]["coef"],
                smoothing_df[smoothing_df["n"] == i]["perplexity"],
                1,
            )
            p = np.poly1d(z)
            plt.plot(
                smoothing_df["coef"],
                p(smoothing_df["coef"]),
                color=colors[int(i) - 1],
                alpha=0.5,
            )
        plt.xlabel("Smoothing Coefficient (log-scale)")
        plt.xticks(
            range(1, 10),
            ["1e-8", "1e-7", "1e-6", "1e-5", "1e-4", "0.001", "0.01", "0.1", "1"],
        )
        plt.title("Smoothing Coefficient versus Perplexity for N-Gram")
        plt.savefig(path.join("plots", "smoothing_plot.png"))

    # Scatterplot of linear interpolation coefficient versus perplexity for each n
    if path.exists(path.join("results", "interpolation_results_scatter.csv")):
        print("Building Interpolation Plot")
        with open(path.join("results", "interpolation_results_scatter.csv"), "r") as f:
            interpolation_df = pd.read_csv(f, dtype={"n": str})
        colors = ["#440154", "#31688e", "#35b779", "#fde725"]

        ax = interpolation_df.plot.scatter(x="coef", y="perplexity", c="n")

        for i in ["1", "2", "3", "4"]:
            z = np.polyfit(
                interpolation_df[interpolation_df["n"] == i]["coef"],
                interpolation_df[interpolation_df["n"] == i]["perplexity"],
                1,
            )
            p = np.poly1d(z)
            plt.plot(
                interpolation_df["coef"],
                p(interpolation_df["coef"]),
                color=colors[int(i) - 1],
                alpha=0.5,
            )
        plt.xlabel("Coefficient")
        plt.title("Interpolation Coefficient versus Perplexity for N-Gram")
        plt.savefig(path.join("plots", "interpolation_plot.png"))

    # Bar chart of base model versus Witten-Bell Discounted model for each n
    if path.exists(path.join("results", "witten_bell_results.csv")):
        print("Building Witten-Bell Plot")
        with open(path.join("results", "witten_bell_results.csv"), "r") as f:
            w_b_df = pd.read_csv(f)

        ax = w_b_df.plot(x="Model", y=["Base", "Witten-Bell"], kind="bar", rot=0)
        plt.xlabel("N-Gram Model")
        plt.ylabel("Perplexity")
        plt.title("Performance of Witten-Bell Discounting")
        plt.savefig(path.join("plots", "wb_plot.png"))
