# Data audit

## Final split sizes

| source    |   test |   train |   val |   All |
|:----------|-------:|--------:|------:|------:|
| firecs    |   3147 |    6228 |  1099 | 10474 |
| shopee    |      0 |    8526 |     0 |  8526 |
| tweeteval |  12259 |   15999 |  2000 | 30258 |
| All       |  15406 |   30753 |  3099 | 49258 |

## Label distribution (rows: source/split)

|                        |   negative |   neutral |   positive |
|:-----------------------|-----------:|----------:|-----------:|
| ('test', 'firecs')     |       1027 |      1087 |       1033 |
| ('test', 'tweeteval')  |       3964 |      5924 |       2371 |
| ('train', 'firecs')    |       2024 |      2165 |       2039 |
| ('train', 'shopee')    |       3000 |      2526 |       3000 |
| ('train', 'tweeteval') |       2493 |      7239 |       6267 |
| ('val', 'firecs')      |        357 |       381 |        361 |
| ('val', 'tweeteval')   |        312 |       869 |        819 |

## Language (heuristic) x source

| source    |    en |   mix |   other |   tl |
|:----------|------:|------:|--------:|-----:|
| firecs    |   521 |  4768 |      32 | 5153 |
| shopee    |    23 |  2319 |      16 | 6168 |
| tweeteval | 29260 |    49 |     939 |   10 |

## Label x language (train) — check for language->label confounds

| lang   |   negative |   neutral |   positive |
|:-------|-----------:|----------:|-----------:|
| en     |      0.158 |     0.448 |      0.393 |
| mix    |      0.235 |     0.289 |      0.475 |
| other  |      0.274 |     0.435 |      0.29  |
| tl     |      0.401 |     0.337 |      0.262 |

## Text length (words) per source

| source    |   mean |   p50 |   p90 |   p99 |   max |
|:----------|-------:|------:|------:|------:|------:|
| firecs    |   26.3 |    24 |    48 |    52 |    57 |
| shopee    |   26.9 |    23 |    49 |    67 |   669 |
| tweeteval |   17.5 |    18 |    25 |    30 |    38 |

## Dedup / contamination counts

```json
{
  "loaded_rows": 83136,
  "dropped_empty_or_short": 0,
  "exact_dedup_removed_train": 187,
  "exact_dedup_removed_val": 0,
  "exact_dedup_removed_test": 25,
  "cross_split_exact_removed_val": 1,
  "cross_split_exact_removed_train": 28,
  "near_dup_removed_train": 76,
  "near_dup_removed_train_by_source": {
    "firecs": 7,
    "tweeteval": 54,
    "shopee": 15
  },
  "cap_removed_tweeteval": 29401,
  "cap_removed_shopee": 4160
}
```

### Near-dup examples removed from train (first 10)

- train[firecs] `ang gandaaaa thank you seller` ~ firecs-eval `ang gandaaaaa thank you seller`
- train[firecs] `thank you poh seller sa uulitin` ~ firecs-eval `thank you seller sa uulitin`
- train[firecs] `got it thank you maganda sya` ~ firecs-eval `maganda sya thank you`
- train[firecs] `ok naman for it s price` ~ firecs-eval `ok naman for it s price thank u`
- train[firecs] `ang ganda nya po subra` ~ firecs-eval `ang ganda po subra`
- train[firecs] `ang ganda thank you seller` ~ firecs-eval `ang ganda nya thank you seller`
- train[firecs] `sobrang ganda thank you seller thank you seller thank you seller thank you selle` ~ firecs-eval `ang ganda nya thank you seller`
- train[tweeteval] `apple ceo apologizes for error ridden new map app apple ceo tim cook apologized ` ~ tweeteval-eval `apple ceo apologizes for error ridden new map app video apple ceo tim cook apolo`
- train[tweeteval] `baltimore job 2nd shift operations leader baltimore pdc at toyota baltimore md t` ~ tweeteval-eval `job baltimore 2nd shift operations leader baltimore pdc at toyota baltimore md t`
- train[tweeteval] `thought for the day my pain may be the reasons for somebody u2019s laugh but my ` ~ tweeteval-eval `my pain may be the reason for somebody u2019s laugh but my laugh must never be t`

## Tokenizer fertility (tokens per word; lower = faster & better fit)

| tokenizer          |    en |   mix |    tl |
|:-------------------|------:|------:|------:|
| distil-mbert       | 1.343 | 1.437 | 1.532 |
| roberta-tagalog    | 1.413 | 1.188 | 1.215 |
| xlm-r (cardiffnlp) | 1.319 | 1.243 | 1.3   |

## Spot-check sample (30 rows, seeded)

|    | source    | split   | lang   | label    | text                                                                                                                     |
|---:|:----------|:--------|:-------|:---------|:-------------------------------------------------------------------------------------------------------------------------|
|  0 | tweeteval | test    | en     | negative | why tf are tanks at a black lives matter protest but they nowhere to be found when the kkk is celebrating trump s v      |
|  1 | tweeteval | val     | en     | positive | i feel like tomorrow on live with kelly and michael they re gonna show the video of shawn singing i don t even know your |
|  2 | shopee    | train   | mix    | negative | naread nmn nung una kayalang nun namove na mga photos videos and music bigla nawala na dina madetect un memcard why nama |
|  3 | tweeteval | val     | en     | positive | olivia jordan only the 2nd woman in history to win both titles miss world united states and miss usa she                 |
|  4 | tweeteval | train   | en     | neutral  | jr u2019s have to go to the pep rally tomorrow                                                                           |
|  5 | firecs    | train   | mix    | neutral  | not yet installed maganda ang product mabigat sana lang talaga magtagal hehe although seller nman black yong order q ehh |
|  6 | tweeteval | train   | en     | neutral  | currently august 12th and i m still waiting for the frank ocean album                                                    |
|  7 | firecs    | test    | mix    | positive | bumili ako 18pcs manipid lang sya pero goods na for the price sana di agad ma worn out yung tela suggest ko wash as deli |
|  8 | tweeteval | test    | en     | neutral  | people with armed security should probably shut up about gun control tcot pjnet p2 ccot nra                              |
|  9 | tweeteval | train   | en     | negative | if anyone else seen it i thought it was pretty stupid when doug baldwin was yelling at russell wilson during the game th |
| 10 | tweeteval | val     | en     | positive | it was a wild night at jazz at the bistro amy schumer cast dug our 2nd set had a comedy jam epic                         |
| 11 | tweeteval | train   | en     | neutral  | did you see that paul mccartney is coming to columbus in october                                                         |
| 12 | firecs    | train   | mix    | positive | maganda yung wipes soft siya at walang amoy very affordable for its price and 80 pieces na siya matagal siyang magagamit |
| 13 | tweeteval | train   | en     | positive | i would also just like to point out that the eagles had a win today                                                      |
| 14 | tweeteval | train   | en     | neutral  | special conference call tonight the 7th at 7 30 pst 10 30 est featuring doug wead doug is going to give us a             |
| 15 | tweeteval | train   | en     | neutral  | who u2019s getting a picture with chris jericho on friday                                                                |
| 16 | tweeteval | train   | en     | negative | so i was at dunkin and this idiot messed up my order 4 times then he said he wasn t giving me my order the 5th like what |
| 17 | shopee    | train   | tl     | neutral  | low qualityyy masyadongg masikippp dii gayaaa nggg ibangg pantss na sizeee 28 medjooo maluwaggg etoo parngg masisira na  |
| 18 | tweeteval | train   | en     | positive | a university uniform in appreciating military veterans he reunited after the game saturday with capt michael p           |
| 19 | tweeteval | test    | en     | negative | hamas doesn t want pals 2b free prosperous they use pals as pawns against israel all about antisemitism not palestinians |
| 20 | tweeteval | train   | en     | positive | last shift in the pub tonight going to see foo fighters on tuesday and then it s back to stirling on wednesday canny wai |
| 21 | shopee    | train   | tl     | negative | hay naku seller kala ko pair yun left and right pero isa lang yung nadeliver hindi sya tugma sa pic nyu tapos order ko b |
| 22 | shopee    | train   | tl     | neutral  | hindi man gumana kahit nanood pa ako sa youtube wala pa rin                                                              |
| 23 | tweeteval | test    | en     | positive | building a great team beginning with you gen flynn                                                                       |
| 24 | firecs    | train   | tl     | negative | 1 bwisit black order pinadala nyo puti minsan nalang ako mag order sa shoppee sablay pa                                  |
| 25 | firecs    | train   | tl     | negative | walang kwenta yong item sayang pera sira at di sya solar nakakadismaya kinansel pa nila yong refund request ko           |
| 26 | tweeteval | test    | en     | negative | you ve probably heard of the galaxy note 7 phones that have been catching fire it all has to do with the battery         |
| 27 | tweeteval | test    | en     | negative | israel iran is smuggling missile technology to hezbollah inside commercial flights iran is incredibly dangerous          |
| 28 | tweeteval | val     | en     | positive | friday get out of the cold join us at rum runners in dennisport 9pm then bundle up saturday and join george              |
| 29 | firecs    | train   | mix    | negative | soft maganda sana kaso mali color ng house slippers i ordered white nag message pa ako to make sure i ship correct size  |

