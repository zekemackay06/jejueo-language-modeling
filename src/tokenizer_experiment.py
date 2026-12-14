from os import path
import os
import pickle

import load_data
from smoothing_experiment import full_smoothing_test
from tokenizer import BPETokenizer, WordTokenizer, WordTokenizerRare


if __name__ == "__main__":
    print("--- Tokenizer testing ---")
    print("Loading data")

    os.chdir("src")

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

    if not path.exists("results"):
        os.mkdir("results")

    with open(path.join("results", "tokenizer_results.csv"), "w") as f:
        f.write("model,bpe,word,rareword\n")
        for n in range(1, MAX_N + 1):
            f.write(
                f"{n}gram,{round(results[0][n - 1])},{round(results[1][n - 1])},{round(results[2][n - 1])}\n"
            )
