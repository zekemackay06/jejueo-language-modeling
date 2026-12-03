from ngram import NGram, LinearInterpolated, KSmoothed
from tokenizer import Tokenizer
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
        tokenizer = Tokenizer()
        tokenizer.train(train, vocab_max=8000)
        tokenizer.upload(os.path.join('models', 'je_8000.json'))

    base_model = NGram(1, tokenizer)
    base_model.train(train)
    with open(os.path.join('models', 'unigram.pkl'), 'wb') as f:
        pickle.dump(base_model, f)
    print(base_model.perplexity(dev))
