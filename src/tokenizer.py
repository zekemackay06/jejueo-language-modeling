from collections import Counter
from itertools import chain
from os import path
import pickle

import load_data


class BPETokenizer:
    """
    Tokenizer object for converting text into list of integer tokens using BPE.
    """

    def __init__(self):
        self.vocab_size = 3
        self.je_to_tk = {"@": 0, "[": 1, "]": 2}
        self.tk_to_je = {0: "@", 1: "[", 2: "]"}

    def train(self, text, vocab_max):
        """
        Creates token vocabulary from text.
        Appends [ (Start of text) and ] (End of text) tokens to each line (these characters do not appear otherwise in data).
        @ is a special token for characters not seen in training data
        """
        # Ready text for tokenization
        je_text = ["[" + i + "]" for i in text.splitlines()]
        je_text_chain = "".join(chain(*je_text))

        # Initial set of tokens: each individual character in text
        chars = set(je_text_chain)
        for i in chars:
            if i not in {"[", "]"}:
                self.tk_to_je[self.vocab_size] = i
                self.je_to_tk[i] = self.vocab_size
                self.vocab_size += 1
        tk_text = list(map(lambda x: self.je_to_tk[x], je_text_chain))

        # Iteratively merges most common pair until target vocabulary size is reached
        while self.vocab_size < vocab_max:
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
                if tk_text[i : i + 2] == [t_1, t_2]:
                    tk_text[i] = self.vocab_size
                    tk_text.pop(i + 1)
                i += 1
            self.vocab_size += 1

    def encode(self, je_text):
        """
        Returns list of tokens from text
        """

        tk_text = [1]
        start_idx = 0
        end_idx = 0
        end_flag = False
        while not end_flag:
            end_idx += 1
            # Behavior when unknown token is read
            if je_text[start_idx] not in self.je_to_tk:
                tk_text.append(0)
            else:
                # Continues to lengthen token until either end of string or token is too long
                while (
                    end_idx < len(je_text)
                    and je_text[start_idx : end_idx + 1] in self.je_to_tk
                ):
                    end_idx += 1
                tk_text.append(self.je_to_tk[je_text[start_idx:end_idx]])
                if end_idx == len(je_text):
                    end_flag = True
                    break
            # print(line, tk_text, start_idx, end_idx)
            start_idx = end_idx
        tk_text.append(2)
        return tk_text

    def decode(self, tk_text):
        """
        Returns text from sentence (list of tokens)
        """
        je_text = ""
        for tk in tk_text:
            if tk not in {1, 2}:
                je_text += self.tk_to_je[tk]

        return je_text


class WordTokenizer(BPETokenizer):
    """
    Converts words into tokens by splitting on word boundaries.
    Reduces words that only appear once in training data to unknown token.
    """

    def train(self, text):
        split_text = text.split()
        word_counts = Counter(split_text)
        for word, ct in word_counts.items():
            if ct > 1:
                self.tk_to_je[self.vocab_size] = word
                self.je_to_tk[word] = self.vocab_size
                self.vocab_size += 1

    def encode_word(self, word):
        if word in self.je_to_tk:
            return self.je_to_tk[word]
        else:
            return 0

    def encode(self, je_text):
        split_text = je_text.split()
        return [1] + list(map(self.encode_word, split_text)) + [2]

    def decode(self, tk_text):
        return list(map(lambda x: self.tk_to_je[x], tk_text))


class WordTokenizerRare(WordTokenizer):
    """
    Converts words to tokens by splitting on word boundaries.
    Keeps words that only appear once in training as separate tokens.
    """

    def train(self, text):
        split_text = text.split()
        word_counts = Counter(split_text)
        for word in word_counts:
            self.tk_to_je[self.vocab_size] = word
            self.je_to_tk[word] = self.vocab_size
            self.vocab_size += 1


class Tokenizer(BPETokenizer):
    """
    I previously used Tokenizer as the name for BPETokenizer, so this avoids breaking old Tokenizer objects
    """

    pass


if __name__ == "__main__":
    # Builds BPE model when run
    train, dev, test = load_data.load()
    tokenizer = BPETokenizer()
    tokenizer.train(train, 8000)
    with open(path.join("models", "je_8000.pkl"), "wb") as f:
        pickle.dump(tokenizer, f)
