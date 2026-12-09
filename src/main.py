from ngram import NGram, LinearInterpolated, KSmoothed
from tokenizer import Tokenizer
import numpy as np
import os
import pickle

if __name__ == '__main__':
    os.chdir('src')

    # TODO - Run helper to create datasets

    with open(os.path.join('data', 'je.train'), 'r', encoding='utf-8') as f:
        train = f.read()
    with open(os.path.join('data', 'je.dev'), 'r', encoding='utf-8') as f:
        dev = f.read()

    # Run tokenizer or upload from file path.
    # Note: training full tokenizer takes about 5 hours (on my PC, maybe faster on better hardware)

    if os.path.exists(os.path.join('models', 'je_8000.pkl')):
        with open(os.path.join('models', 'je_8000.pkl'), 'rb') as f:
            tokenizer = pickle.load(f)
    else:
        print('Training tokenizer')
        tokenizer = Tokenizer()
        tokenizer.train(train, vocab_max=8000)
        tokenizer.upload(os.path.join('models', 'je_8000.json'))

    """
    Building/importing n-gram models from n=1-5
    """
    models = [None] * 5
    for n in range(1, 6):
        if os.path.exists(os.path.join('models', f'{n}gram.pkl')):
            print(f'Importing {n}-gram model')
            with open(os.path.join('models', f'{n}gram.pkl'), 'rb') as f:
                models[n-1] = pickle.load(f)
        else:
            print(f'Building {n}-gram model')
            coefs = [0 for i in range(n)]
            models[n-1] = KSmoothed(n, tokenizer, coefs)
            models[n-1].train(train)
            with open(os.path.join('models', f'{n}gram.pkl'), 'wb') as f:
                pickle.dump(models[n-1], f)

    """
    Calculating the best combination of smoothing coefficients for n-gram models.
    Models use backoff by default, so coef[n] is the coefficient for calculating n-gram probability
    For each n-gram, optimal coefficients appear to be proportional to vocabulary size ^ n
    """
    coef_opts = [100 ** -i for i in range(-2, 3)]
    for n, model in enumerate(models, 1):
        model_best_coef = (None, np.inf)
        for i in range(len(coef_opts) ** n):
            coef_assignment = np.base_repr(i, len(coef_opts))
            coef_assignment = "0" * \
                (n - len(coef_assignment)) + coef_assignment
            model.coef = [coef_opts[
                int(assign)] / (model.tokenizer.vocab_size ** idx) for idx, assign in enumerate(coef_assignment)]
            print(model.coef)
            pp = model.perplexity(dev)
            if not model_best_coef[0] or pp <= model_best_coef[1]:
                model_best_coef = (model.coef, pp)
        print(
            f"{n}-gram model perplexity on dev set: {model_best_coef[1]:.3f} with coefficients {model_best_coef[0]}")

    """
    Calculating the best partition for linear interpolation
    """
    coef_opts = [i / 10 for i in range(1, 10)]
    bigram_interpolated_model = LinearInterpolated(2, tokenizer)
    bigram_interpolated_model.n_gram_counts = models[1].n_gram_counts
    bigram_interpolated_model.context_counts = models[1].context_counts

    for i in range(9):
        bigram_interpolated_model.coef = ((i / 10) + 0.1, 0.9 - (i / 10))
        print(i, bigram_interpolated_model.perplexity(dev))
