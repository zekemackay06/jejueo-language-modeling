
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

This project implements N-Gram models of Jejueo text. It runs five experiments of N-Gram language model specifications to improve language model performance in Jejueo. Performance is measured by the perplexity metric as is standard for language modeling tasks. No performance-based evaluations were done on the data due to a lack of available resources (e.g. machine translation, question-answer datasets) and the simplicity of N-Gram models.

= Experiment Results

All models were trained on the train split of JIT (160,000 sentences). Perplexity evaluations and parameter fine-tuning were done on the dev split (5,000 sentences). Models from 1-gram to 5-gram are evaluated, though many sentences in the data are less than five tokens long.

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
== Laplace Smoothing Coefficients

== Linear Interpolation Coefficients

== Witten-Bell Discounting

== ????

= LLM Usage
Microsoft Copilot was used sparingly during this project solely to aid with my various struggles with Git. This report and all code was written with absolutely no assistance from any LLMs.

// Uncomment this to include your bibliography:
#add-bib-resource(read("references.bib"))
#print-acl-bibliography()