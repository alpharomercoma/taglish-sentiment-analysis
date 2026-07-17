# Test-set evaluation — `models/final`

- test rows: **15,406**  
- accuracy: **0.7257**  
- macro F1: **0.7292**  
- weighted F1: **0.7244**  
- temperature (fitted on val): **1.074**, ECE raw **0.0472** -> calibrated **0.0352**

## Per-class report

```
              precision    recall  f1-score   support

    negative     0.7003    0.8103    0.7513      4991
     neutral     0.7391    0.6634    0.6992      7011
    positive     0.7445    0.7300    0.7372      3404

    accuracy                         0.7257     15406
   macro avg     0.7279    0.7346    0.7292     15406
weighted avg     0.7277    0.7257    0.7244     15406
```

## Slices

### By source

| source    |     n |   accuracy |   macro_f1 |   weighted_f1 |
|:----------|------:|-----------:|-----------:|--------------:|
| tweeteval | 12259 |     0.7015 |     0.6995 |        0.7001 |
| firecs    |  3147 |     0.8198 |     0.8223 |        0.821  |

### By language (heuristic)

| lang   |     n |   accuracy |   macro_f1 |   weighted_f1 |
|:-------|------:|-----------:|-----------:|--------------:|
| en     | 11497 |     0.6996 |     0.6997 |        0.6975 |
| tl     |  1545 |     0.8117 |     0.8125 |        0.8128 |
| mix    |  1447 |     0.8252 |     0.8174 |        0.8264 |
| other  |   917 |     0.7514 |     0.6915 |        0.7527 |

### FiReCS slice per class (paper reference: weighted F1 0.84)

```
              precision    recall  f1-score   support

    negative     0.8607    0.8306    0.8454      1027
     neutral     0.7295    0.7792    0.7536      1087
    positive     0.8844    0.8519    0.8679      1033

    accuracy                         0.8198      3147
   macro avg     0.8249    0.8206    0.8223      3147
weighted avg     0.8232    0.8198    0.8210      3147
```

## Baseline comparison

```json
{
  "majority": {
    "val": {
      "accuracy": 0.4034,
      "macro_f1": 0.1916,
      "weighted_f1": 0.2319
    },
    "test": {
      "accuracy": 0.4551,
      "macro_f1": 0.2085,
      "weighted_f1": 0.2847
    }
  },
  "tfidf_logreg": {
    "C": 1.0,
    "val": {
      "accuracy": 0.6947,
      "macro_f1": 0.6942,
      "weighted_f1": 0.6942
    },
    "test": {
      "accuracy": 0.6296,
      "macro_f1": 0.6322,
      "weighted_f1": 0.6292
    }
  }
}
```
