# NoLiMa results, Llama 3.1 8B Instruct

## Accuracy by context length

| needle set | length | n tests | haystacks | ours, % | 95% Wilson CI | paper, % | paper inside CI? |
|---|---|---|---|---|---|---|---|
| needle_set.json | 250 | 1450 | 5 | 63.0 | [60.4, 65.4] |  |  |
| needle_set.json | 500 | 1450 | 5 | 60.7 | [58.2, 63.2] |  |  |
| needle_set.json | 1000 | 1450 | 5 | 49.9 | [47.3, 52.4] | 65.7 | no |
| needle_set.json | 2000 | 1450 | 5 | 35.4 | [33.0, 37.9] | 54.4 | no |
| needle_set.json | 4000 | 1450 | 5 | 22.5 | [20.4, 24.7] | 44.1 | no |
| needle_set.json | 8000 | 1450 | 5 | 15.2 | [13.4, 17.1] | 31.9 | no |
| needle_set_ONLYDirect.json | 1000 | 700 | 5 | 88.4 | [85.8, 90.6] |  |  |
| needle_set_ONLYDirect.json | 8000 | 700 | 5 | 83.3 | [80.3, 85.9] |  |  |
| needle_set_w_Distractor.json | 1000 | 1450 | 5 | 21.4 | [19.3, 23.6] |  |  |
| needle_set_w_Distractor.json | 8000 | 1450 | 5 | 4.1 | [3.2, 5.3] |  |  |

**Same tests, rand_book_1.txt:** 1K = 59.0%, 8K = 14.5%, ratio 8K/1K = 0.25 (paper: 65.7 → 31.9, ratio 0.49).

**Base score** (per pair: mean over haystacks, max over 250/500/1K; then mean): 66.9 (paper 76.7); threshold 0.85 × base = 56.9.

Lengths at or above the threshold: [250, 500] (paper: effective length 1K).

## One-hop vs two-hop (main needle set), %

```
question_type   onehop  twohop  twohop2
context_length                         
250               68.0    56.8     56.7
500               65.4    52.2     64.0
1000              60.4    35.6     41.3
2000              46.4    17.6     36.0
4000              34.5     3.8     20.7
8000              25.5     1.4      6.0
```

## By needle depth (main needle set), %

```
depth           0.0    24.0   52.0   76.0   100.0
context_length                                   
250              71.0   65.5   67.2   59.7   51.4
500              71.4   56.2   60.7   62.4   52.8
1000             68.3   46.2   50.3   41.7   42.8
2000             59.7   37.9   20.7   29.3   29.3
4000             29.7   17.9   23.4   15.9   25.5
8000             19.3    4.5   16.9   17.9   17.2
```

## One-hop vs two-hop, pooled (twohop and twohop2), %

```
hop     one-hop  two-hop
length                  
250        68.0     56.8
500        65.4     54.9
1000       60.4     36.9
2000       46.4     21.8
4000       34.5      7.7
8000       25.5      2.5
```

## Default vs inverted order, %

```
order   default  inverted
length                   
250        71.9      54.1
500        69.5      51.9
1000       58.5      41.2
2000       39.7      31.0
4000       27.7      17.2
8000       17.9      12.4
```

## Examples of wrong answers at 8K

- `0401_T17_C02_onehop`, depth 0%, gold **Caleb** → model: 'There is no mention of a character going to Helsinki in the provided book snippet.'
- `0401_T17_C02_onehop`, depth 24%, gold **Mandy** → model: 'There is no mention of Helsinki in the provided book snippet.'
- `0401_T17_C02_onehop`, depth 52%, gold **Caleb** → model: 'There is no information in the provided book snippet that indicates any character has been to Helsinki.'
- `0401_T17_C02_onehop`, depth 100%, gold **Diana** → model: 'There is no mention of a character going to Helsinki in the provided book snippet.'
- `0401_T15_C02_onehop`, depth 0%, gold **Caleb** → model: 'There is no mention of a character being in Frankfurt in the provided book snippet.'
- `0401_T15_C02_onehop`, depth 24%, gold **Mandy** → model: 'There is no mention of Frankfurt in the provided book snippet.'
- `0401_T15_C02_onehop`, depth 52%, gold **Caleb** → model: 'There is no mention of Frankfurt in the provided book snippet.'
- `0401_T15_C02_onehop`, depth 76%, gold **Caleb** → model: 'There is no information in the provided book snippet that mentions a character going to Frankfurt.'
