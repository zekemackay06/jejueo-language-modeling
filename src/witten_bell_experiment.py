from os import path
import os
import pickle

from ngram import NGram
import load_data


if __name__ == "__main__":
    print("--- Witten-Bell Discounting testing ---")
    MAX_N = 5
    SMOOTHING_COEFS = [0.1, 0.01, 0.001, 0.001, 0.001]

    # Loading data and building models
    print("Loading data")
    train, test, dev = load_data.load()

    with open(path.join("models", "je_8000.pkl"), "rb") as f:
        tokenizer = pickle.load(f)

    models = [None] * MAX_N
    for n in range(1, MAX_N + 1):
        print(f"Building {n}-gram model")
        models[n - 1] = NGram(n, tokenizer)
        models[n - 1].train(train)

    # Testing base smoothed model and Witten-Bell model
    perplexities = []
    for n, model in enumerate(models, 1):
        print(f"Testing {n}-gram base model")
        model.smoothing_coef = SMOOTHING_COEFS
        pp_0 = model.perplexity(dev)
        print(f"Testing {n}-gram discounted model")
        model.witten_bell = True
        pp_1 = model.perplexity(dev)
        perplexities.append([pp_0, pp_1])

    # Outputting to file
    if not path.exists("results"):
        os.mkdir("results")

    with open(path.join("results", "witten_bell_results.csv"), "w") as f:
        f.write("Model,Base,Witten-Bell\n")
        for n, (pp_0, pp_1) in enumerate(perplexities, 1):
            f.write(f"{n}gram,{pp_0:.2f},{pp_1:.2f}\n")
