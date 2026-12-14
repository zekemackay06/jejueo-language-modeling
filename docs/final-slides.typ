#import "@preview/typslides:1.3.4": *

// Project configuration
#show: typslides.with(
  ratio: "16-9",
  theme: "greeny",
  font: "Segoe UI",
  font-size: 20pt,
  link-style: "color",
  show-progress: true,
)

// The front slide is the first slide of your presentation
#front-slide(
  title: "N-Gram Language Modeling in Jejueo",
  authors: "Zeke Mackay",
)

#slide(title: "Language Introduction")[
  #grid(
    columns: (1fr, 1fr),
    gutter: 12pt
    ,
    [
  - Closely related to Korean, minority language in South Korea
  - Critically endangered, with 5,000 native speakers
    ]    ,
    [
      #image("img/Jeju_Province_in_South_Korea.svg")
    ]
  )
  
]

#slide(title: "Project Goals")[
  - Create multipurpose language modeling scripts
  - Apply models to Jejueo text
  - Evaluate efficacy of LM tuning techniques on non-English text
]

#slide(title: "Tokenization")[
  #grid(
    columns: (1fr, 1fr),
    gutter: 12pt
    ,
    [
  - BPE: Creates tokens based on most common strings of characters
  - (Rare) Word Tokenization: Splits by word, including/excluding words that only appear once in training
    - Performs poorly - agglutinative languages have very low frequency of individual words, BPE better captures words with several morphemes
    ]    ,
    [
      #image("../src/plots/tokenizer_plot.png")
    ]
  )
]

#slide(title: "Laplace Smoothing")[
    #grid(
    columns: (1fr, 1fr),
    gutter: 12pt
    ,
    [
    - Very small coefficients, especially for larger models
    - Results from sparse data for large n-grams

    ]    ,
    [
      #image("../src/plots/smoothing_plot.png")
    ]
  )
]

#slide(title: "Linear Interpolation")[
      #grid(
    columns: (1fr, 1fr),
    gutter: 12pt
    ,
    [
    - Assigns some weight to unigram, bigram, etc probabilities
    - High-performance models weight bigram probability highest
    - Best model includes trigram probability, but not 4-gram
    ]    ,
    [
      #image("../src/plots/interpolation_plot.png")
    ]
  )
]

#slide(title: "Witten-Bell Discounting")[
     #grid(
    columns: (1fr, 1fr),
    gutter: 12pt
    ,
    [
      - Caps the amount of probability weight assigned to all unseen tokens
      - Improves performance, especially on larger n-grams
    ]    ,
    [
      #image("../src/plots/wb_plot.png")
    ]
  )
]

#slide(title: "Context Sizes")[
  - Bigram models have the best performance overall
  - After n=2, increasingly larger models have substantially worse performance
  - Quirk of dataset: Many sentences are very few tokens long. 
  - Bigram perplexity may be artificially inflated, as "." followed by \</s\> is extremely common
]

#slide(title: "Future Direction")[
  - More optimization of N-Gram models
  - More sophisticated architectures
]