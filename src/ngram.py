from collections import defaultdict
import numpy as np


class NGram:
    def __init__(
        self, n, tokenizer, smoothing_coef=[], interpolation_coef=[], witten_bell=False
    ):
        self.n = n
        self.tokenizer = tokenizer
        self.n_gram_counts = [defaultdict(int) for i in range(self.n)]
        self.context_counts = [defaultdict(int) for i in range(self.n)]
        if smoothing_coef:
            self.smoothing_coef = smoothing_coef
        else:
            self.smoothing_coef = [1] + [0] * (self.n - 1)
        if interpolation_coef:
            self.interpolation_coef = interpolation_coef
        else:
            self.interpolation_coef = [0] * self.n
        self.witten_bell = witten_bell
        self.bell_prior = {}

    def train(self, text):
        """
        Given list of sentence strings, trains N-gram model.

        Attributes created:
        self.n_gram_counts: list[dict[tuple[int], int]], for each i, is a dict[tuple[int]] of the counts of each (i+1)-gram
        self.context_counts: list[dict[tuple[int], int]], for each i, is the total number of times each i-gram occurs as context for an (i+1)-gram model
        """
        text_split = text.splitlines()

        for sent in text_split:
            sent_tk = self.tokenizer.encode(sent)
            for tk_idx in range(1, len(sent_tk)):
                for i in range(self.n):
                    context_start_idx = max(0, tk_idx - i)
                    self.n_gram_counts[i][
                        tuple(sent_tk[context_start_idx : tk_idx + 1])
                    ] += 1
                    self.context_counts[i][
                        tuple(sent_tk[context_start_idx:tk_idx])
                    ] += 1

    def prob(self, result):
        """
        Calculates probability of result given context.
        """
        if self.witten_bell:
            if len(result) == 1:
                t = len(self.n_gram_counts[0])
            elif tuple(result[:-1]) in self.bell_prior:
                t = self.bell_prior[tuple(result[:-1])]
            else:
                t = len(
                    [
                        n_gram
                        for n_gram in self.n_gram_counts[len(result) - 1]
                        if n_gram[:-1] == tuple(result[:-1])
                    ]
                )
                self.bell_prior[tuple(result[:-1])] = t
            n = self.context_counts[len(result) - 1][tuple(result[:-1])]
            if tuple(result) in self.n_gram_counts[len(result) - 1]:
                # print(
                #     "seen",
                #     n,
                #     t,
                #     self.n_gram_counts[len(result) - 1][tuple(result)],
                #     self.n_gram_counts[len(result) - 1][tuple(result)] / (n + t),
                # )
                return self.n_gram_counts[len(result) - 1][tuple(result)] / (n + t)
            else:
                z = self.tokenizer.vocab_size - self.bell_prior[tuple(result[:-1])]
                # print("unseen", z, n, t, t / (z * n + t))
                return t / (z * (n + t))

        # Models where smoothing is used
        elif set(self.interpolation_coef) == {0}:
            return self.smooth_prob(result)
        # Models where interpolation is used
        else:
            prob_total = 0
            for n, coef in enumerate(self.interpolation_coef, 1):
                if coef > 0:
                    prob_total += self.smooth_prob(result[-n:]) * coef
            return prob_total

    def smooth_prob(self, result):
        """
        Sub-method of prob
        """
        # print(
        #     result,
        #     self.n_gram_counts[len(result) - 1][tuple(result)],
        #     self.context_counts[len(result) - 1][tuple(result[:-1])],
        # )
        num = (
            self.n_gram_counts[len(result) - 1][tuple(result)]
            + self.smoothing_coef[len(result) - 1]
        )
        den = self.context_counts[len(result) - 1][
            tuple(result[:-1])
        ] + self.smoothing_coef[len(result) - 1] * (self.tokenizer.vocab_size)
        return num / den

    def perplexity(self, text):
        """
        Calculates model perplexity on data.
        """
        self.bell_t = {}
        log_ps = []
        for sent in text.splitlines():
            sent_tk = self.tokenizer.encode(sent)
            for tk_idx in range(1, len(sent_tk) - 1):
                context_start_idx = max(0, tk_idx - self.n + 1)
                prob = self.prob(sent_tk[context_start_idx : tk_idx + 1])
                # print(
                #     f"{prob:.8f}, '{
                #         self.tokenizer.decode(sent_tk[context_start_idx : tk_idx + 1])
                #     }'"
                # )
                if prob == 0:
                    return np.inf
                log_ps.append(prob)
        return np.exp(-np.mean(np.log(log_ps)))
