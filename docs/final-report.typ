
// This is a minimal starting document for tracl, a Typst style for ACL.
// See https://typst.app/universe/package/tracl for details.


#import "@preview/tracl:0.8.1": *
#import "@preview/pergamon:0.7.1": *



#show: doc => acl(doc,
  anonymous: false,
  title: [N-Gram Language Modeling in Jejueo],
  authors: make-authors(
    (
      name: "Zeke Mackay",
      affiliation: [#email("afmackay@wisc.edu")]
    ),
  ),
)


= Introduction

Jejueo (제주어) is the language native to Jeju Island in South Korea. Jejueo and Korean are the two Koreanic languages that are still spoken. The two languages are very similar, likely having diverged between 500-1000 years ago. The language is classified by UNESCO as critically endangered, and faces two major challenges in revitalization.

The South Korean government has long resisted classifying Jejueo as a language separate from Korean. South Korea maintains that Korean is the one national language of Korea, and all other speech varieties in the Korean community are dialects of Korean. This is not supported by the research, which has found mutually intelligibility of Jejueo and Korean is sufficiently low such that they should be classified as separate languages.

Furthermore, Jejueo is primarily spoken by the grandparent generation on Jeju island. UNESCO estimates only 1-2% of the population of Jeju (5,000-10,000 people) speak Jejueo. Younger residents of Jeju Island have comparatively little speaking and understanding ability in Jejueo. #citet("yang2019jejueo")

= Data Source

#link("https://arxiv.org/abs/1911.12071")[Jejueo Datasets for Machine Translation and Speech Synthesis]

From 2014-2018, the Center for Jeju Studies interviewed native Jejueo speakers, transcribed these interviews, and translated them into Korean. These were compiled into Jejueo Interview Transcripts (JIT) for computational use by Park et al. at Kakao Brain in 2019. The data is all publicly available and use for computational analysis is encouraged. #citet("park2019datasets")

= Problem

This project implements N-Gram language models in Jejueo for n=1-5, and then implements several language modeling tuning techniques to test their effect on model performance. There are several goals of this modeling:
- Create scripts that can build multipurpose language models.
- Apply these models to Jejueo text. These may be used as statistical tools for computational analysis of the language and/or function in simple language modeling tasks (e.g. as a segment of a speech transcriber or spell-checker).
-  Investigate the efficacies of various language model tuning techniques on a language that is orthographically, morphologically, and syntactically dissimilar from English.

= Results

All models were trained on the train split of JIT (160,000 sentences). Perplexity evaluations and parameter fine-tuning were done on the dev split (5,000 sentences). 

All evaluation is done using the perplexity metric, where a lower score indicates a better model. As these models are so simplistic, and Jejueo lacks LM tuning datasets (e.g. of question/answer pairs), no better metric can be used to evaluate the data.

== Context Sizes

Models were tested from n=1 (Unigram) to n=5 (5-Gram). Across the experiments, bigram models performed best, followed by trigram, unigram, 4-gram, then 5-gram. This may be attributable to multiple factors:
- JIT contains a high density of very short (often one-word) sentences. This quirk of the dataset may have made models with more context less useful since they were given a much smaller set of data than models with less context.
- The problem of sparsity grows multiplicatively with context size. With 8,000 tokens, there are 64 million possible bigrams and more than 10^19 possible 5-grams. The overwhelming majority of these never occur. Techniques like Laplace smoothing do not help this issue for large n. These models assign most of the probability mass to unseen tokens.

== Tokenization Algorithms

The following three tokenization algorithms were tested for accuracy:
- Byte-Pair Encoding (BPE): BPE initially treats each character (Representing a full syllable, as Jejueo uses the Hangeul writing system) as a separate token. It then iteratively merges the most common pair of consecutive tokens into one token until a target vocabulary size (8,000) is reached. BPE tokens do not cross word boundaries.
- Word Tokenization: Each word in the training dataset is assigned as one token. Words that only appear once in the training dataset are mapped to a special unknown token ("@").
- Rare Word Tokenization: Each word in the training dataset is assigned as one token, including words that only appear once in the training dataset.

Laplace-smoothed (using optimal coefficients, see section 4.2) N-Gram models trained on these tokenization algorithms had the following performances:

#figure(
table(
  columns: (auto, auto, auto, auto),
  [*Model*], [*BPE*], [*Word*], [*Rare Word*],
  [Unigram], [*737*], [1109], [4243],
  [Bigram], [*144*], [1274], [8425],
  [Trigram], [*511*], [8073], [43255],
  [4-Gram], [*2032*], [20261], [73672],
  [5-Gram], [*3770*], [25133], [80674]
),
caption: [Tokenization Algorithm Perplexities]
)

BPE performs substantially better than either word tokenization method. One reason for this may be that Jejueo is an agglutinative language, where a series of distinct affixes is added to most words. As such, most words appearing in text are very rare. BPE, which splits most words into multiple tokens, more closely matches the morphological structure of Jejueo.

Notably, this implementation of BPE handles unseen tokens poorly, since its base models assign no probability mass to unknown tokens in training. As such, small smoothing coefficients are required for all future results.

== Laplace Smoothing Coefficients

Laplace (or add-k) smoothing is a method which assigns a low, non-zero probability to unseen tokens in the dataset. It estimates that each unseen n-gram appears k times. This experiment tests for the most effective value of k, ranging from 10^-8 to 1. The following is the most effective smoothing coefficient for each n-gram model:

#figure(
  table(
    columns: (auto, auto, auto),
    [*Model*], [*Optimal k Value*], [*Perplexity*],
    [Unigram], [0.1], [750],
    [Bigram], [0.01], [148],
    [Trigram], [0.001], [538],
    [4-Gram], [0.001], [2115],
    [5-Gram], [0.001], [3791]
  ),
  caption: [Laplace Smoothing Optimal Perplexities]
)

As models get larger, the optimal Laplace smoothing coefficient tends to decrease. This is reasonable, as, for larger models, Laplace smoothing requires assigning a larger proportion of probability mass to unseen results. Models perform best by assigning low, non-zero probability mass to unseen results.

== Linear Interpolation Coefficients

Linear Interpolation estimates the probability of a result as the weighted average of its probability under multiple N-Gram models. For example, it may return a bigram probability that is slightly skewed towards the unigram and trigram probabilities. The best-performing Linear Interpolation coefficients for each N-Gram model is as follows:

#figure(
  table(
    columns: (auto, auto, auto),
    [*Model*], [*Coefficients (Unigram, Bigram, ...)*], [*Perplexity*],
    [Unigram], [(1)], [750],
    [Bigram], [(0.1, 0.9)], [137],
    [Trigram], [(0.1, 0.7, 0.2)], [119],
    [4-Gram], [(0.1, 0.6, 0.2, 0.1)], [121]
  ),
  caption: [Linear Interpolation Optimal Perplexities]
)

Coefficient options were limited to multiples of 0.1, as using more specific options vastly increases the number of possible models to be tested. Again, the best models place a high weight on bigram probability. Notably, though, the best-performing model across all experiments was the linear interpolation with 10% unigram, 70% bigram, and 20% trigram. However, no interpolated model including 4-gram probability performed better than the best Trigram interpolated model.

== Witten-Bell Discounting

Witten-Bell Discounting is a method similar to Laplace Smoothing to address the issue of sparsity in large n-grams. To avoid the problem of assigning too much probability mass to unseen tokens, it estimates the total probability mass of all unseen tokens, and estimates the probability of each unseen token as an equal portion of that mass. #cite("witten1991zero")

#figure(
  table(
    columns: (auto, auto, auto),
    [*Model*], [*Base Perplexity*], [*Witten-Bell Perplexity*],
    [Unigram], [*737*], [739],
    [Bigram], [144], [*137*],
    [Trigram], [511], [*413*],
    [4-Gram], [2032], [*1935*],
    [5-Gram], [3770], [*3678*]
  ),
  caption: [Base Model versus Witten-Bell Model Perplexities]
)

Witten-Bell Discounting provides an improvement in perplexity, especially among models with more context. It does not improve the performance of the Unigram model, as that model does not suffer from sparsity issues. However, as models get larger, the performance gains attributable to Witten-Bell Discounting become larger.

= Future Direction

In addition to the techniques tested in these experiments, more improvements can be made to N-Gram language models, including skip-gram modeling and Good-Turing discounting. However, N-Gram models as a whole are severely limited in performance. They are useful statistical tools, but cannot be used for most practical linguistic tasks (e.g. answering questions or verifying syntax). Future practical language models in Jejueo would have to use the Transformer architecture seen in modern LLMs. Alternatively, an existing open-weight LLM could be fine-tuned with Jejueo text to improve LLM resources in Jejueo.

= LLM Usage
Microsoft Copilot was used sparingly during this project solely to aid with my various struggles with Git. This report and all code was written with no assistance from any LLMs.

// Uncomment this to include your bibliography:
#add-bib-resource(read("references.bib"))
#print-acl-bibliography()