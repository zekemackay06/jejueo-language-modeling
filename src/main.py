import os
import pickle
from os import path

import pandas as pd
import numpy as np

import load_data
from ngram import NGram
from tokenizer import Tokenizer, WordTokenizer, WordTokenizerRare

if __name__ == "__main__":
    train, test, dev = load_data.load()

    """
    Runs tokenizer or imports from file je_8000.pkl.
    so a completed tokenizer is included in the repository.
    """

    # if path.exists(path.join("models", "je_8000.pkl")):
    #     with open(path.join("models", "je_8000.pkl"), "rb") as f:
    #         tokenizer = pickle.load(f)
    # else:
    #     print("Training tokenizer")
    #     tokenizer = Tokenizer()
    #     tokenizer.train(train, vocab_max=8000)
    #     tokenizer.upload(path.join("models", "je_8000.json"))

    tokenizer = WordTokenizerRare()
    tokenizer.train(train)

    """
    Building/importing n-gram models from n=1-3
    """
    models = [None] * 5
    for n in range(1, 6):
        if path.exists(path.join("modelsj", f"{n}gram.pkl")):
            print(f"Importing {n}-gram model")
            with open(path.join("models", f"{n}gram.pkl"), "rb") as f:
                models[n - 1] = pickle.load(f)
        else:
            print(f"Building {n}-gram model")
            models[n - 1] = NGram(n, tokenizer)
            models[n - 1].train(train)
            with open(path.join("models", f"{n}gram.pkl"), "wb") as f:
                pickle.dump(models[n - 1], f)

    """
    Calculating the best combination of smoothing coefficients for n-gram models.
    Models use backoff by default, so coef[n] is the coefficient for calculating n-gram probability
    """
    coef_opts = [10**i for i in range(-8, 1)]
    smoothed_model_pps = {}
    optimal_coefs = []
    for n, model in enumerate(models, 1):
        model_best_coef = (None, np.inf)
        for c in coef_opts:
            model.smoothing_coef = optimal_coefs + [c]
            # print(model.coef)
            pp = model.perplexity(dev)
            smoothed_model_pps[tuple(model.smoothing_coef)] = pp
            print(model.smoothing_coef, pp)
            if pp < model_best_coef[1]:
                model_best_coef = (c, pp)
        optimal_coefs.append(model_best_coef[0])

    if not path.exists("results"):
        os.mkdir("results")
    with open(path.join("results", "smoothed_models_wt.pkl"), "wb") as f:
        pickle.dump(smoothed_model_pps, f)

    # witten_bell_model_pps = []
    # for n, model in enumerate(models, 1):
    #     if n == 1:
    #         continue
    #     model.witten_bell = True
    #     pp = model.perplexity(dev)
    #     print(n, pp)
    #     witten_bell_model_pps.append(pp)
    #     model.witten_bell = False

    """
    Calculating the best partition for linear interpolation
    """
    # coef_opts = [i / 10 for i in range(1, 10)]
    # bigram_interpolated_model = LinearInterpolated(2, tokenizer)
    # bigram_interpolated_model.n_gram_counts = models[1].n_gram_counts
    # bigram_interpolated_model.context_counts = models[1].context_counts

    # for i in range(9):
    #     bigram_interpolated_model.coef = ((i / 10) + 0.1, 0.9 - (i / 10))
    #     print(i, bigram_interpolated_model.perplexity(dev))
