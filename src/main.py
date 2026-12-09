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
        print('Training tokenizer')
        tokenizer = Tokenizer()
        tokenizer.train(train, vocab_max=8000)
        tokenizer.upload(os.path.join('models', 'je_8000.json'))

    # Build n-gram models, n=1 to n=5

    models = [None] * 5
    for n in range(1, 6):
        if os.path.exists(os.path.join('modelsf', f'{n}gram.pkl')):
            print(f'Importing {n}-gram model')
            with open(os.path.join('models', f'{n}gram.pkl'), 'rb') as f:
                models[n-1] = pickle.load(f)
        else:
            print(f'Building {n}-gram model')
            coefs = [10 ** -i for i in range(n)]
            models[n-1] = KSmoothed(n, tokenizer, coefs)
            models[n-1].train(train)
            with open(os.path.join('models', f'{n}gram.pkl'), 'wb') as f:
                pickle.dump(models[n-1], f)

    for n, model in enumerate(models, 1):
        print(f"{n}-gram model perplexity on dev set: {model.perplexity(dev)}")
