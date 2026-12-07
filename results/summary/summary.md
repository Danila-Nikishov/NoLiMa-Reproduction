# NoLiMa results, Llama 3.1 8B Instruct

## Accuracy by context length

| needle set | length | n tests | pairs | haystacks | rows | ours, % | 95% CI, pairs | 95% CI, rows | paper, % | paper inside CI? |
|---|---|---|---|---|---|---|---|---|---|---|
| needle_set.json | 250 | 1450 | 58 | 5 | all | 63.0 | [54.8, 70.8] | [60.4, 65.4] |  |  |
| needle_set.json | 500 | 1450 | 58 | 5 | all | 60.7 | [52.8, 68.2] | [58.2, 63.2] |  |  |
| needle_set.json | 1000 | 1450 | 58 | 5 | all | 49.9 | [41.9, 57.6] | [47.3, 52.4] | 65.7 | no |
| needle_set.json | 2000 | 1450 | 58 | 5 | all | 35.4 | [27.8, 43.2] | [33.0, 37.9] | 54.4 | no |
| needle_set.json | 4000 | 1450 | 58 | 5 | all | 22.5 | [15.4, 30.0] | [20.4, 24.7] | 44.1 | no |
| needle_set.json | 8000 | 1450 | 58 | 5 | all | 15.2 | [8.9, 22.1] | [13.4, 17.1] | 31.9 | no |
| needle_set_ONLYDirect.json | 1000 | 700 | 28 | 5 | all | 88.4 | [82.4, 93.9] | [85.8, 90.6] |  |  |
| needle_set_ONLYDirect.json | 8000 | 700 | 28 | 5 | all | 83.3 | [75.1, 90.6] | [80.3, 85.9] |  |  |
| needle_set_w_Distractor.json | 1000 | 1450 | 58 | 5 | all | 21.4 | [15.3, 28.1] | [19.3, 23.6] |  |  |
| needle_set_w_Distractor.json | 8000 | 1450 | 58 | 5 | all | 4.1 | [2.3, 6.2] | [3.2, 5.3] |  |  |

The verdict column and every error bar use the interval over pairs (20,000 bootstrap draws resampling the question-needle pairs). The row interval is the Wilson interval over all rows and is shown only for comparison: it assumes the rows are independent, which they are not.

## Run bookkeeping

|                                        |    n |   errors |   truncated | providers    |   mean_prompt_tokens |   sec_per_test |
|:---------------------------------------|-----:|---------:|------------:|:-------------|---------------------:|---------------:|
| ('needle_set.json', 250)               | 1450 |        0 |           0 | not recorded |                355.5 |            0.5 |
| ('needle_set.json', 500)               | 1450 |        0 |           0 | not recorded |                605.5 |            0.5 |
| ('needle_set.json', 1000)              | 1450 |        0 |           0 | not recorded |               1105.4 |            0.5 |
| ('needle_set.json', 2000)              | 1450 |        0 |           0 | not recorded |               2105.5 |            0.6 |
| ('needle_set.json', 4000)              | 1450 |        0 |           0 | not recorded |               4105.5 |            0.8 |
| ('needle_set.json', 8000)              | 1450 |        0 |           0 | not recorded |               8105.6 |            0.7 |
| ('needle_set_ONLYDirect.json', 1000)   |  700 |        0 |           0 | not recorded |               1105.6 |            0.5 |
| ('needle_set_ONLYDirect.json', 8000)   |  700 |        0 |           0 | not recorded |               8105.7 |            0.6 |
| ('needle_set_w_Distractor.json', 1000) | 1450 |        0 |           0 | not recorded |               1117.9 |            3.2 |
| ('needle_set_w_Distractor.json', 8000) | 1450 |        0 |           0 | not recorded |               8118.1 |            0.7 |

**Same tests, rand_book_1.txt:** 1K = 59.0%, 8K = 14.5%, ratio 8K/1K = 0.25 (paper: 65.7 -> 31.9, ratio 0.49).

**Base score** (per pair: mean over haystacks, max over 250/500/1K; then mean): 66.9 (paper 76.7); threshold 0.85 x base = 56.9.

Lengths at or above the threshold: [250, 500] (paper: effective length 1K).

## One-hop vs two-hop (main needle set), %

|   context_length |   onehop |   twohop |   twohop2 |
|-----------------:|---------:|---------:|----------:|
|              250 |     68   |     56.8 |      56.7 |
|              500 |     65.4 |     52.2 |      64   |
|             1000 |     60.4 |     35.6 |      41.3 |
|             2000 |     46.4 |     17.6 |      36   |
|             4000 |     34.5 |      3.8 |      20.7 |
|             8000 |     25.5 |      1.4 |       6   |

## By needle depth (main needle set), %

|   context_length |   0.0 |   24.0 |   52.0 |   76.0 |   100.0 |
|-----------------:|------:|-------:|-------:|-------:|--------:|
|              250 |  71   |   65.5 |   67.2 |   59.7 |    51.4 |
|              500 |  71.4 |   56.2 |   60.7 |   62.4 |    52.8 |
|             1000 |  68.3 |   46.2 |   50.3 |   41.7 |    42.8 |
|             2000 |  59.7 |   37.9 |   20.7 |   29.3 |    29.3 |
|             4000 |  29.7 |   17.9 |   23.4 |   15.9 |    25.5 |
|             8000 |  19.3 |    4.5 |   16.9 |   17.9 |    17.2 |

## One-hop vs two-hop, pooled (twohop and twohop2), %

|   length |   one-hop |   two-hop |
|---------:|----------:|----------:|
|      250 |      68   |      56.8 |
|      500 |      65.4 |      54.9 |
|     1000 |      60.4 |      36.9 |
|     2000 |      46.4 |      21.8 |
|     4000 |      34.5 |       7.7 |
|     8000 |      25.5 |       2.5 |

## Default vs inverted order, %

|   length |   default |   inverted |
|---------:|----------:|-----------:|
|      250 |      71.9 |       54.1 |
|      500 |      69.5 |       51.9 |
|     1000 |      58.5 |       41.2 |
|     2000 |      39.7 |       31   |
|     4000 |      27.7 |       17.2 |
|     8000 |      17.9 |       12.4 |

## Examples of wrong answers at 8000 tokens

- `0401_T17_C02_onehop`, depth 0%, gold **Caleb** -> model: 'There is no mention of a character going to Helsinki in the provided book snippet.'
- `0401_T17_C02_onehop`, depth 24%, gold **Mandy** -> model: 'There is no mention of Helsinki in the provided book snippet.'
- `0401_T17_C02_onehop`, depth 52%, gold **Caleb** -> model: 'There is no information in the provided book snippet that indicates any character has been to Helsinki.'
- `0401_T17_C02_onehop`, depth 100%, gold **Diana** -> model: 'There is no mention of a character going to Helsinki in the provided book snippet.'
- `0401_T15_C02_onehop`, depth 0%, gold **Caleb** -> model: 'There is no mention of a character being in Frankfurt in the provided book snippet.'
- `0401_T15_C02_onehop`, depth 24%, gold **Mandy** -> model: 'There is no mention of Frankfurt in the provided book snippet.'
- `0401_T15_C02_onehop`, depth 52%, gold **Caleb** -> model: 'There is no mention of Frankfurt in the provided book snippet.'
- `0401_T15_C02_onehop`, depth 76%, gold **Caleb** -> model: 'There is no information in the provided book snippet that mentions a character going to Frankfurt.'
