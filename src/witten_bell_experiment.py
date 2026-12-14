from os import path
import pickle

from ngram import NGram
import load_data


if __name__ == "__main__":
    print("--- Witten-Bell Discounting testing ---")
    MAX_N = 5
    SMOOTHING_COEFS = [0.1, 0.01, 0.001, 0.001, 0.001]

    print("Loading data")
    train, test, dev = load_data.load()

    with open(path.join("models", "je_8000.pkl"), "rb") as f:
        tokenizer = pickle.load(f)

    models = [None] * MAX_N
    for n in range(1, MAX_N + 1):
        print(f"Building {n}-gram model")
        models[n - 1] = NGram(n, tokenizer)
        models[n - 1].train(train)

    perplexities = []
    for n, model in enumerate(models, 1):
        model.smoothing_coef = SMOOTHING_COEFS
        pp_0 = model.perplexity(dev)
        model.witten_bell = True
        pp_1 = model.perplexity(dev)
        perplexities.append([pp_0, pp_1])

    with open(path.join("results", "witten_bell_results.csv"), "w") as f:
        f.write("n,base_perplexity,w_b_perplexity\n")
        for n, (pp_0, pp_1) in enumerate(perplexities, 1):
            f.write(f"{n},{pp_0:.2f},{pp_1:.2f}\n")
