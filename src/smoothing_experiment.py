import numpy as np
from os import path
import os
import pickle

from ngram import NGram
import load_data


def smoothing_test(model, dataset, prev_coefs, coef_opts=[10**i for i in range(-8, 1)]):
    """Tests smoothing of one n-gram model with all smoothing options"""
    model_best_coef = (None, np.inf)
    model_pps = {}
    for c in coef_opts:
        model.smoothing_coef = prev_coefs + [c]
        # print(model.coef)
        pp = model.perplexity(dataset)
        model_pps[tuple(model.smoothing_coef)] = pp
        if pp < model_best_coef[1]:
            model_best_coef = (c, pp)
    return model_best_coef, model_pps


def full_smoothing_test(
    tokenizer, train, dev, max_n=5, coef_opts=[10**i for i in range(-8, 1)]
):
    """Tests smoothing of a family of models from n=1 to n=MAX_N"""
    models = [None] * max_n
    for n in range(1, max_n + 1):
        print(f"Building {n}-gram model")
        models[n - 1] = NGram(n, tokenizer)
        models[n - 1].train(train)

    prev_coefs = []
    opt_pps = []
    pps = {}
    for n, model in enumerate(models, 1):
        print(f"Testing smoothing coefficients on {n}-gram model")
        (coef, perplexity), model_pps = smoothing_test(
            model, dev, prev_coefs, coef_opts
        )
        prev_coefs.append(coef)
        opt_pps.append(perplexity)
        pps.update(model_pps)
    return opt_pps, pps


def scatter_coef(coef):
    """
    Helper function to create data for scatter plot.
    """
    if coef == 0:
        return 0
    else:
        return round(np.log10(coef) + 9)


if __name__ == "__main__":
    print("--- Laplace smoothing testing ---")
    print("Loading data")

    train, dev, test = load_data.load()
    MAX_N = 5
    with open(path.join("models", "je_8000.pkl"), "rb") as f:
        tokenizer = pickle.load(f)
    _, pps = full_smoothing_test(tokenizer, train, dev, MAX_N)

    # File output for viewing
    with open(path.join("results", "smoothing_results.csv"), "w") as f:
        title_row = ""
        for i in range(1, MAX_N + 1):
            title_row += f"{i}gram_coef,"
        f.write(title_row + "perplexity\n")
        for coef, pp in pps.items():
            row = ""
            for i in coef:
                row += f"{i},"
            for _ in range(MAX_N - len(coef)):
                row += "0,"
            row += f"{pp:.2f}\n"
            f.write(row)

    if not path.exists("results"):
        os.mkdir("results")

    # File output for scatter plot
    with open(path.join("results", "smoothing_results_scatter.csv"), "w") as f:
        f.write("n,coef,perplexity\n")
        for coef, pp in pps.items():
            for n, c in enumerate(coef, 1):
                f.write(f"{n},{scatter_coef(c)},{round(pp)}\n")
