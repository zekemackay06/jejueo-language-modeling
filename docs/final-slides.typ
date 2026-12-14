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

#slide(title: "Project Introduction")[
  #grid(
    columns: (1fr, 1fr),
    gutter: 12pt
    ,
    [
  - Closely related to Korean, minority language in South Korea
  - Critically endangered, with 5,000 native speakers
  - Goal: Create accurate N-Gram language models
    - Evaluate various () methods for non-English language models
    ]    ,
    [
      #image("img/Jeju_Province_in_South_Korea.svg")
    ]
  )
  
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