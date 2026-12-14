from os import path
import pickle

import load_data
from smoothing_experiment import full_smoothing_test
from tokenizer import BPETokenizer, WordTokenizer, WordTokenizerRare


if __name__ == "__main__":
    print("--- Tokenizer testing ---")
    print("Loading data")
    train, test, dev = load_data.load()

    MAX_N = 5
    tokenizer_opts = [BPETokenizer, WordTokenizer, WordTokenizerRare]
    results = []
    for tokenizer_class in tokenizer_opts:
        # Creates tokenizer object (either importing from file or training, depending on tokenizer type)
        if tokenizer_class == BPETokenizer and path.exists(
            path.join("models", "je_8000.pkl")
        ):
            print("Importing BPETokenizer")
            with open(path.join("models", "je_8000.pkl"), "rb") as f:
                tokenizer = pickle.load(f)
        else:
            print(f"Training {tokenizer_class.__name__}")
            tokenizer = tokenizer_class()
            tokenizer.train(train)
        opt_pp, _ = full_smoothing_test(tokenizer, train, dev, MAX_N)
        results.append(opt_pp)

    with open(path.join("results", "tokenizer_results.csv"), "w") as f:
        title_row = "Tokenizer,"
        for i in range(1, MAX_N + 1):
            title_row += f"{i}-gram,"
        f.write(title_row + "\n")
        for opt, res in zip(tokenizer_opts, results):
            row = opt.__name__ + ","
            for r in res:
                row += f"{r:.2f},"
            f.write(row + "\n")
