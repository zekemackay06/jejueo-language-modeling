library(tidyverse)


tokenizer_exp <- read_csv(file.path('results','tokenizer_results.csv'))
tokenizer_exp <- tokenizer_exp %>% pivot_longer(-Tokenizer)
tokenizer_exp

tk_viz <- ggplot(tokenizer_exp,aes(x=name, y=value, fill=Tokenizer))
tk_viz <- tk_viz + geom_col(position="dodge") + labs(
  title='Model Perplexity versus Tokenization Algorithm', 
  x='Model', y='Perplexity')
ggsave(file.path('plots','tokenizer.png'))