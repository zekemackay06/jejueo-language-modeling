import numpy as np
from ngram import NGram


def smoothing_test(model, dataset, prev_coefs, coef_opts=[10**i for i in range(-8, 1)]):
    model_best_coef = (None, np.inf)
    model_pps = {}
    for c in coef_opts:
        model.smoothing_coef = prev_coefs + [c]
        # print(model.coef)
        pp = model.perplexity(dataset)
        model_pps[tuple(model.smoothing_coef)] = pp
        if pp < model_best_coef[1]:
            model_best_coef = (c, pp)
    return model_best_coef, model_pps


def full_smoothing_test(
    tokenizer, train, dev, max_n=5, coef_opts=[10**i for i in range(-8, 1)]
):
    models = [None] * max_n
    for n in range(1, max_n + 1):
        models[n - 1] = NGram(n, tokenizer)
        models[n - 1].train(train)

    prev_coefs = []
    opt_pps = []
    pps = {}
    for n, model in enumerate(models, 1):
        (coef, perplexity), model_pps = smoothing_test(
            model, dev, prev_coefs, coef_opts
        )
        prev_coefs.append(coef)
        opt_pps.append(perplexity)
        pps.update(model_pps)
    return opt_pps, pps


if __name__ == "__main__":
    pass
