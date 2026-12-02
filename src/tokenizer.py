from collections import Counter
from itertools import chain
import json
from time import time


class Tokenizer():
    """
    Tokenizer object for converting text into list of integer tokens.
    """

    def __init__(self):
        self.vocab_size = 3
        self.je_to_tk = {
            '@': 0,
            '\\': 1,
            '/': 2
        }
        self.tk_to_je = {
            0: '@',
            1: '\\',
            2: '/'
        }

    def train(self, text, vocab_max):
        """
        Creates token vocabulary from text.
        Appends \\ (Start of text) and / (End of text) tokens to each line (these characters do not appear otherwise in data).
        @ is a special token for characters not seen in training data
        """
        # Ready text for tokenization
        je_text = ['\\' + i + '/' for i in text.splitlines()]
        je_text_chain = ''.join(chain(*je_text))

        # Initial set of tokens: each individual character in text
        chars = set(je_text_chain)
        for i in chars:
            if i not in {'/', '\\'}:
                self.tk_to_je[self.vocab_size] = i
                self.je_to_tk[i] = self.vocab_size
                self.vocab_size += 1
        tk_text = list(map(lambda x: self.je_to_tk[x], je_text_chain))

        # Iteratively merges most common pair until target vocabulary size is reached
        while self.vocab_size < vocab_max:
            t_start = time()
            # Find most common pair, ignoring pairs including start/end token and first tokens ending in space
            pairs = list(zip(tk_text, tk_text[1:]))
            for (t_1, t_2), _ in Counter(pairs).most_common():
                if t_1 > 2 and t_2 > 2 and self.tk_to_je[t_1][-1] != " ":
                    break

            # Create new token merging most common pair
            new_pair_je = self.tk_to_je[t_1] + self.tk_to_je[t_2]
            self.tk_to_je[self.vocab_size] = new_pair_je
            self.je_to_tk[new_pair_je] = self.vocab_size

            # Merge all instances of new token in tokenized text
            i = 0
            while i <= len(tk_text):
                if tk_text[i:i+2] == [t_1, t_2]:
                    tk_text[i] = self.vocab_size
                    tk_text.pop(i+1)
                i += 1
            self.vocab_size += 1
            print(self.vocab_size - 1976, round(time() - t_start))

    def encode(self, text):
        """
        Returns list of tokens from text
        """
        je_text = ['\\' + i + '/' for i in text.splitlines()]
        je_text_chain = ''.join(list(chain(*je_text)))

        tk_text = []
        start_idx = 0
        end_idx = 0
        while True:
            end_idx += 1

            # Behavior when end of string is reached
            if end_idx >= len(je_text_chain):
                tk_text.append(self.je_to_tk[je_text_chain[start_idx:]])
                return tk_text

            # Behavior when unknown token is reached
            if je_text_chain[start_idx] not in self.je_to_tk:
                tk_text.append(0)

            # Updates end_idx until token is too long
            while je_text_chain[start_idx:end_idx+1] in self.je_to_tk:
                end_idx += 1

            # Adds token to tokenized text list
            tk_text.append(self.je_to_tk[je_text_chain[start_idx:end_idx]])
            start_idx = end_idx
        return tk_text

    def decode(self, tk_text):
        """
        Returns text from list of tokens
        """
        return "".join(map(lambda x: self.tk_to_je[x], tk_text))

    def download(self, path):
        with open(path, 'r') as f:
            self.tk_to_je = json.load(f)
        self.vocab_size = len(self.tk_to_je)
        self.je_to_tk = {je: tk for tk, je in self.tk_to_je.items()}

    def upload(self, path):
        with open(path, 'w') as f:
            json.dump(self.tk_to_je, f)
