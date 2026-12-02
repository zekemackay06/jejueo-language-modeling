from ngram import NGram, LinearInterpolated, KSmoothed
from tokenizer import Tokenizer


if __name__ == '__main__':
    tokenizer = Tokenizer()

    with open('C:\\Users\\zekem\\OneDrive\\Documents\\jejueo-language-modeling\\src\\data\\je.train', 'r', encoding='utf-8') as f:
        je_text = f.read()

    tokenizer.train(je_text, vocab_max=8000)
    tokenizer.upload('src/data/je_8000.json')
