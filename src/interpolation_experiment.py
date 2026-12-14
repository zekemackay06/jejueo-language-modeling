import numpy as np
import pickle
from os import path
import os

from ngram import NGram
import load_data


if __name__ == "__main__":
    print("--- Linear Interpolation Test ---")

    # Hyperparameters; MAX_N is set to 4 in this experiment to save compute time
    MAX_N = 4
    COEF_OPTS = [i * 0.1 for i in range(10)]
    SMOOTHING_COEFS = [0.1, 0.01, 0.001, 0.001, 0.001]

    # Data import and model building
    print("Loading data")
    train, test, dev = load_data.load()

    with open(path.join("models", "je_8000.pkl"), "rb") as f:
        tokenizer = pickle.load(f)
    print("Building model")
    model = NGram(MAX_N, tokenizer)
    model.train(train)
    model.smoothing_coef = SMOOTHING_COEFS

    # Testing each possible linear combination of unigram to 4-gram
    coef_results = {}
    for i in range(len(COEF_OPTS) ** (MAX_N - 1)):
        # Assigns coefficients based on a seed. Seeds range through all possibilities 0.1-0.9 unigram-trigram
        seed = np.base_repr(i, base=len(COEF_OPTS))
        coefs = list(map(lambda x: COEF_OPTS[int(x)], list(seed)))
        if len(coefs) < MAX_N - 1:
            zeros = [0] * (MAX_N - 1 - len(coefs))
            coefs = zeros + coefs
        if sum(coefs) > 1:
            continue
        coefs.append(1 - sum(coefs))

        # Run perplexity calculation
        model.interpolation_coef = coefs
        pp = model.perplexity(dev)
        coef_results[tuple(coefs)] = pp

    # Write file with coefficient values and perplexity
    if not path.exists("results"):
        os.mkdir("results")

    with open(path.join("results", "interpolation_results.csv"), "w") as f:
        title_row = ""
        for i in range(1, MAX_N + 1):
            title_row += f"{i}gram_coef,"
        f.write(title_row + "perplexity\n")
        for coef, pp in coef_results.items():
            row = ""
            for i in coef:
                row += f"{i:.1f},"
            row += f"{pp:.2f}\n"
            f.write(row)

    # Write file with coefficient value for each n and perplexity. Used in plotting coefficient vs perplexity
    with open(path.join("results", "interpolation_results_scatter.csv"), "w") as f:
        f.write("n,coef,perplexity\n")
        for coef, pp in coef_results.items():
            for n, c in enumerate(coef, 1):
                f.write(f"{n},{c},{pp}\n")
