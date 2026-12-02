from collections import defaultdict
import numpy as np


class NGram():
    def __init__(self, n, tokenizer):
        self.n = n
        self.tokenizer = tokenizer
        self.n_gram_counts = [defaultdict(int) for i in range(self.n)]
        self.context_counts = [defaultdict(int) for i in range(self.n)]

    def train(self, text):
        """
        Given list of sentence strings, trains N-gram model.

        Attributes created:
        self.n_gram_counts: list[dict[tuple[int], int]], for each i, is a dict[tuple[int]] of the counts of each (i+1)-gram
        self.context_counts: list[dict[tuple[int], int]], for each i, is the total number of times each i-gram occurs as context for an (i+1)-gram model
        """
        for sent in text:
            sent_tk = self.tokenizer.encode(sent)
            for tk_idx in range(len(sent_tk)):
                for i in range(self.n):
                    context_start_idx = max(0, tk_idx - i)
                    self.n_gram_counts[i][tuple(
                        sent_tk[context_start_idx:tk_idx+1])] += 1
                    self.context_counts[i][tuple(
                        sent_tk[context_start_idx:tk_idx])] += 1

    def prob(self, result):
        """
        Calculates probability of result given context.
        """
        return self.n_gram_counts[len(result) - 1][tuple(result)] / self.context_counts[len(result) - 1][tuple(result[:-1])]

    def perplexity(self, text):
        """
        Calculates model perplexity on data. 
        """
        log_ps = []
        for sent in text:
            sent_tk = self.tokenizer.encode(sent)
            for tk_idx in range(len(sent_tk)):
                context_start_idx = max(0, tk_idx - self.n + 1)
                prob = self.prob(sent_tk[context_start_idx:tk_idx+1])
                if prob == 0:
                    return np.inf
                log_ps.append(np.log(prob))
        return np.exp(-np.mean(log_ps))


class KSmoothed(NGram):
    """
    Implements N-Gram model with add-k smoothing.
    add_k_coef: tuple[float] of length n. For each i, determines the smoothing coefficient for (i+1)-grams.
    """

    def __init__(self, n, tokenizer, add_k_coef=()):
        super().__init__(n, tokenizer)
        self.coef = add_k_coef

    def prob(self, result):
        num = self.n_gram_counts[len(
            result)-1][tuple(result)] + self.coef[len(result)-1]
        den = self.context_counts[len(result)-1][tuple(result[:-1])] + self.coef[len(
            result)-1] * (self.tokenizer.vocab_len ** len(result))
        return num / den


class LinearInterpolated(NGram):
    """
    Implements N-Gram model with linear interpolation.
    linear_interpolated_coef: tuple[float] of length n, sum = 1. For each i, determines the weight of the (i+1)-gram probability.
    """

    def __init__(self, n, tokenizer, linear_interpolated_coef=()):
        super().__init__(n, tokenizer)
        self.coef = linear_interpolated_coef

    def prob(self, result):
        prob_list = [0] * self.n
        for i in range(len(result)-1):
            # This might not work
            prob_list[self.n-i-1] = super().prob(result[i:])
        return np.dot(prob_list, self.coef)
