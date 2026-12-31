# Quaternion Price Predictor

A machine learning project using Quaternion Mathematics to predict asset prices and momentum.

## Installation

### 1. Python Backend
Install the Python dependencies using pip:
```bash
pip install -r requirements.txt
```

### 2. React Frontend (NPM)
The frontend requires Node.js and NPM. Navigate to the `web/` directory and install the dependencies:
```bash
cd web
npm install
```

## Running the Application

1. **Start the API Server**
```bash
python api.py
```
This will start the FastAPI backend on `http://127.0.0.1:8000`.

2. **Start the Frontend Dashboard**
Open a new terminal and run:
```bash
cd web
npm run dev
```
Navigate to the provided localhost URL (e.g., `http://localhost:5173`) to view the dashboard!

## News Headlines

`news_fetcher.py` stores up to 20 Bitcoin headlines per UTC day in `cached_data/news.db`, spread across news sites. They are not used by the models yet.

1. Download `coindesk-crypto-news-2020-2025.csv` from [Hugging Face](https://huggingface.co/datasets/maryamfakhari/crypto-news-coindesk-2020-2025) into `cached_data/`. Its licence (CC BY-NC 4.0) allows non-commercial use only.
2. Run `python news_fetcher.py`. Running it again is safe. Add `--status` to see daily coverage without importing.

The dataset's timestamps are in Iran local time; the importer converts them to UTC.

## Headline Sentiment

`sentiment_analyzer.py` rates each stored headline from -1 (very bearish) to 1 (very bullish) with a language model running on your own machine. Scores are not used by the models yet.

1. Install [Ollama](https://ollama.com) and download the model (5.2 GB):
   ```bash
   ollama pull qwen3:8b
   ```
2. Run `python sentiment_analyzer.py`. You can stop it at any time; the next run carries on from there.

Coin names, dates and price levels are hidden from the model, because it may remember what happened after older headlines.

To check the ratings, run `python sentiment_analyzer.py --evaluate`. It compares them with `sentiment_labels.csv`. Fill in `your_label` with `bullish`, `neutral` or `bearish` to replace Claude's label on any row.

### Daily features

`sentiment_features.py` turns the scores into one row per price candle: the average mood, how much headlines disagree, and whether there was any news. Averages are pulled towards neutral on days with few headlines. Run it to see a yearly summary.

A day's row only uses headlines that were public before that day's close. Headlines stamped in the last five hours of a day count towards the next one, because some sites stamp articles early.

### Sentiment page

The web app's Sentiment page shows the daily mood under the Bitcoin price, and the headlines for any day you pick. It is for context only: the main models don't use it. It reads saved scores, so Ollama doesn't need to be running, and it ends where the stored news does.

### Models with sentiment

The LSTM and Extended MTL can take the three daily features as extra context. With the app running, train one with:

```bash
curl -X POST "http://localhost:8000/api/train?model_type=lstm&model_name=lstm_sentiment&epochs=25&sentiment=true"
```

These models are only trained and tested on days the stored news covers, so their chart ends where the news does. They can't be compared on one chart with models tested on newer prices, and they only work on `BTC-USD`.

### Does sentiment help?

`python sentiment_verdict.py` trains both models with sentiment, without it, and with it shuffled onto the wrong days. It covers six test periods and five random seeds, 180 trainings in all. Results are saved to `cached_data/sentiment_verdict.csv`; add `--summary` to print them again without training.

## Does the Quaternion Structure Help?

The LSTM and MTL models use quaternion-shaped inputs but ordinary layers. `quaternion_lstm.py` has a true quaternion LSTM, whose weights are quaternions applied with the Hamilton product. The app doesn't use it.

`python range_verdict.py` tests it on forecasting the next day's Bitcoin price range (high to low). Each input quaternion is one candle: body, upper wick, lower wick and relative volume, for the last 1, 7 and 30 days. It is compared with the same model with its inputs grouped at random, and with an ordinary LSTM with the same number of weights. That is 144 trainings over eight yearly test periods. Each of the six workers needs about 0.6 GB of memory. Results are saved to `cached_data/range_verdict.csv`; add `--summary` to print them again without training.

Result for 2019 to 2026 (squared error on the log of the range, lower is better):

| Forecast | Error |
|---|---|
| Straight-line fit on the average range of the last 1, 7 and 30 days | 0.299 |
| Ordinary LSTM | 0.330 |
| Quaternion LSTM | 0.348 |
| Quaternion LSTM, inputs grouped at random | 0.352 |
| Repeat today's range | 0.460 |

The quaternion structure did not help. All models used the same settings, and none were tuned.

### With sentiment as the fourth input

`sentiment_qnn.py` makes each day one quaternion: the current price (relative to its 30-day average), tomorrow's expected high and low (relative to the close), and the headline sentiment score. It predicts the next close. The app doesn't use it.

The expected high and low come from `price_bounds.py`, which fits a straight line for each on the last 1, 7 and 30 days. They are averages, not limits: from February 2022 to January 2025 the price went past each one on about 35% of days. They are also 97% correlated, so they add little to each other.

`python sentiment_qnn.py` tests it like `sentiment_verdict.py`: with sentiment, without it and with it on the wrong days, next to an ordinary LSTM. That is 180 trainings, about 5 minutes. Average error of the next close, in %:

| Model | With sentiment | Without | Wrong days |
|---|---|---|---|
| Quaternion LSTM | 1.973 | 1.949 | 1.965 |
| Ordinary LSTM | 1.945 | 1.961 | 1.964 |

Repeating today's close gives 1.929, better than all of them. Sentiment lowered the ordinary LSTM's error slightly, but mostly by making it predict smaller moves, not better ones.

### Buy and sell signals from indicators

`signal_qnn.py` makes each day one quaternion of technical indicators: RSI, ADX, ATR as a share of the price, and relative volume (`indicators.py`). They were picked from 12 common ones on data before 2019 for the least overlap. The model gives the chance that Bitcoin is higher five days later; above 50% is a buy. The app doesn't use it.

`python signal_qnn.py` tests it on 2019 to 2026 with 96 trainings and a progress bar; `--summary` prints the saved results. Trading figures include a 0.1% cost per switch:

| | Log loss (lower is better) | Ranking skill (0.5 is chance) | Yearly return |
|---|---|---|---|
| Quaternion LSTM | 0.704 | 0.501 | 28.9% |
| Ordinary LSTM | 0.703 | 0.506 | 26.7% |
| Logistic regression, same indicators | 0.695 | 0.496 | 33.0% |
| No indicators | 0.694 | 0.5 within each year | 37.6% |
| Holding Bitcoin | | | 37.6% |

The signals were not shown to carry information. The quaternion model says "buy" on 88% of days, so it mostly holds Bitcoin and loses a little by stepping out at the wrong times.

### Letting a model choose the inputs

`feature_pool.py` gathers 40 daily values: everything above plus Ether, Nasdaq, the dollar, the VIX, Bitcoin futures funding rates (from Binance) and the day of the week. `feature_chooser.py` learns which four to feed the quaternion LSTM, using training days only. The app doesn't use it.

`python chooser_verdict.py` tests it from February 2022 to February 2025 in 60 rounds, about 5 to 8 minutes with a progress bar; `--summary` prints the saved results. Average error, lower is better:

| Forecast | Next day's range | Higher in 5 days? |
|---|---|---|
| Quaternion LSTM, chosen four | 0.288 | 0.739 |
| Ordinary LSTM, chosen four | 0.285 | 0.730 |
| Quaternion LSTM, all 40 | 0.357 | 0.732 |
| Quaternion LSTM, random four | 0.420 | 0.700 |
| Simple forecast, no network | 0.321 | 0.697 |

For the range, choosing helped: it beat random inputs, all inputs and the simple forecast. It almost always picked today's range, the expected high and the day of the week. A check made after seeing the results shows why: the day of the week was the missing piece. The straight-line fit scores 0.282 once it has it too, so no network is needed.

For direction, choosing made things worse. The picks changed from run to run, which is a sign of fitting noise.

### Expected high and low on the price chart

`python bounds_chart.py` downloads the latest prices and draws each day's expected high and low over the Bitcoin price, as one page: `visualizations/price_bounds.html`. The bands also use the day of the week, which lowers the average miss slightly (high 1.458% to 1.447%, low 1.540% to 1.528%, 2019 to 2026).

Twelve patterns around the bands were checked. Two stood out on Bitcoin and are marked on the chart: a second close in a row above the band (5 days later, 2.3 points better than average) and a close below a narrow band (2.0 points worse). Neither is a proven signal. With that many checks, luck gives something as strong 5% and 10% of the time, and on days without the same pattern on Bitcoin, neither worked on six other coins.

The app's Predict page shows the same bands and patterns; the "Bands" and "Markers" buttons turn them off. They need about two years of daily prices. The app starts from 2020 rather than 2014, so a few markers differ from the page above.

### A signal from the price and its band

`band_signal.py` makes each day one quaternion that says how the price sat in its expected range: where it closed, how far it went past the expected high and low, and how wide the band was compared with its last 90 days. The model gives the chance that Bitcoin is higher five days later. The app doesn't use it.

`python band_signal.py` tests it on the same days and by the same rule as the indicator signals above, with 96 trainings in about 3 minutes; `--summary` prints the saved results.

| | Log loss (lower is better) | Ranking skill (0.5 is chance) | Yearly return |
|---|---|---|---|
| Quaternion LSTM | 0.699 | 0.521 | 33.5% |
| Ordinary LSTM | 0.702 | 0.523 | 29.9% |
| Logistic regression, same inputs | 0.694 | 0.525 | 37.6% |
| No inputs | 0.694 | 0.515 | 37.6% |
| Holding Bitcoin | | | 37.6% |

The signal was not shown to carry information: the quaternion model beat "no inputs" in only 2 of 8 years. It says "buy" on 91% of days.

## Well-Known Trading Rules

The app's Rules page shows 13 well-known trading rules on any coin or share: where each one stands now, when it held in the past, and what it earned after costs. `trading_rules.py` has the exact rules. Their settings are the usual ones and were not tuned. The page uses each asset's full price history, back to 1990.

The rules come from the notes below. The sources and what they say are as given in those notes and were not checked again.

| Rule | What the notes say |
|---|---|
| 12-month momentum, skipping the latest month | The most widely repeated finding, but it can crash sharply. [Source](https://link.springer.com/content/pdf/10.1007/s11408-022-00417-8.pdf?pdf=button) |
| 52-week high | Beat past returns in the original US study, with less follow-up. [Source](https://academicnewsletter.sufe.edu.cn/info/361244) |
| 10-month trend filter | Cuts losses more than it raises returns. [Source](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7707479) |
| 12-month trend, long and short | A 2020 re-test found little evidence asset by asset. [Source](https://profiles.wustl.edu/en/publications/time-series-momentum-is-it-there/) |
| 1-week and 1-month reversal | Well documented, but costs may exceed the profit. [Source](https://users.nber.org/~confer/2004/mmsu04/goyal.pdf) |
| 50, 150 and 200-day averages | No predictive power on 1987 to 2011 data. [Source](https://law-journals-books.vlex.com/vid/predictability-simple-technical-trading-rules-855670296) |
| RSI 14, MACD 12/26/9, Bollinger 20/2 | No strong evidence for these settings. |
| Fibonacci levels | Not looked up. |

### Do they work?

`python rules_verdict.py` tests them in about 20 seconds. Each rule's timing is compared with the same positions slid along the price history, and a rule passes only if fewer than 5% of slides do as well, counting the best of all 13 rules each time. Slides are compared before costs. Yearly returns are after a 0.1% cost per switch, with nothing earned on cash. Tests end on 28 December 2026.

| Rule | Bitcoin from Oct 2015: yearly return | Worst fall | SPY from Feb 1994: yearly return | Worst fall |
|---|---|---|---|---|
| Just holding | 60.6% | -83% | 10.6% | -55% |
| 12-month momentum | 48.9% | -85% | 10.5% | -34% |
| 52-week high | 39.1% | -43% | 7.1% | -31% (passes) |
| 10-month trend filter | 61.9% | -73% | 8.7% | -37% |
| 12-month trend, long and short | 39.8% | -90% | 7.9% | -47% |
| 1-week reversal | 6.0% | -72% | 5.9% (passes) | -41% |
| 1-month reversal | 9.0% | -69% | 3.3% | -52% |
| 50-day average | 78.9% | -58% | 2.9% | -52% |
| 150-day average | 80.1% | -61% | 6.4% | -38% |
| 200-day average | 62.6% | -70% | 7.6% | -31% (passes) |
| RSI | 12.9% | -65% | 4.8% | -55% |
| MACD | 62.4% (passes) | -51% | 2.3% | -43% |
| Bollinger | -0.9% | -82% | 6.6% | -55% |
| Fibonacci levels | 45.8% | -89% | 7.5% | -27% (passes) |

Add tickers to run the same test on other assets, such as `python rules_verdict.py QQQ IWM`. Doing so for the rules that passed:

- **MACD on Bitcoin** did not repeat on any of six other coins (ETH, LTC, XRP, BNB, ADA, DOGE), and trailed holding from 2023 on.
- **1-week reversal** also passed on EWJ, but not on QQQ, IWM, EFA or EEM. On SPY its profit does not survive costs.
- **200-day average** had a smaller worst fall than holding on SPY and all five other funds, and a lower return on all six. The size of the gap varied: it passed on IWM, narrowly missed on EFA, and was small on EWJ.

The 50-day average beat holding on six of seven coins. It is not independent evidence, because coins move together: on days when a coin's own rule differs from Bitcoin's, it adds nothing.

The momentum, 52-week high and reversal studies rank many stocks, so the script also holds the best three of nine US sector funds each month since 1999. None beat holding all nine: momentum earned 9.7% a year, the 52-week high 6.4% and 1-month reversal 6.6%, against 9.2%.

### Do better thresholds help?

Not reliably, so the app keeps the usual ones. `python tune_rules.py` tunes all 13 rules on 13 assets, plus the biquaternion oscillator's buy and sell level on Bitcoin and SPY, in about 25 seconds.

At the start of each year every rule picks the thresholds with the best return per unit of risk (Sharpe ratio, after costs) on the days before, then trades that year with them. The first three years are only learned from. "Hindsight" picks the best thresholds on the same days it trades, which nobody could have done.

| Average Sharpe ratio, 13 rules on 13 assets | |
|---|---|
| Usual thresholds | 0.421 |
| Tuned on past data only | 0.414 |
| Hindsight | 0.537 |

New thresholds had to beat the usual ones by more than chance over all assets, and do so on coins and on funds separately. None passed:

- **150-day average:** the closest. A margin of a few percent around the average gave a gain over all assets together (interval above zero), but not on coins, and only on 4 of 6 funds. Most of it came from SPY and IWM. With 14 comparisons, one such result is likely to be luck.
- **1-week reversal:** tuning made it clearly worse, on 12 of 13 assets.
- **RSI:** hindsight doubled its Sharpe ratio (0.35 to 0.71), but tuning on past data lowered it to 0.29. The best levels kept changing.
- **Oscillator:** its level was tuned to 0.8 on Bitcoin and 0.6 on SPY. The Sharpe ratio stayed near zero (0.01 to 0.08), and the pick changed in about half the years.

### As inputs for the quaternion model

`python rules_qnn.py` feeds the values behind the rules to the quaternion LSTM as three quaternions a day (slow, medium and fast), and tests it like the indicator signals above. The app doesn't use it.

| | Log loss (lower is better) | Ranking skill (0.5 is chance) | Yearly return |
|---|---|---|---|
| Quaternion LSTM | 0.706 | 0.491 | 31.8% |
| Ordinary LSTM | 0.700 | 0.497 | 33.9% |
| Logistic regression, same inputs | 0.710 | 0.502 | 40.9% |
| No inputs | 0.695 | 0.515 | 37.6% |
| Holding Bitcoin | | | 37.6% |

The signal was not shown to carry information. The quaternion model was worse than "no inputs", by more than chance would explain.

### A biquaternion oscillator that trades

`rules_oscillator.py` turns the eight ideas into one buy and sell oscillator. A biquaternion is a quaternion with complex parts, so eight numbers: one per idea. The network (`BiquaternionLSTM` in `quaternion_lstm.py`) reads 30 days and gives a value from -1 to 1. Above 0.3 is a buy, below -0.3 is a sell, and a trade stays open until the opposite signal.

It is trained on trading profit after costs, with the market's average rise taken out so that it can't simply learn to buy and never sell. Batch size and learning rate were chosen on made-up data. On that data it found a link that is right 80% of the time, but barely found one that is right 60% of the time.

`python rules_oscillator.py` trains 192 networks in about 6 minutes, with a progress bar; `--summary` prints the saved results. All trades are on days the networks never saw, after a 0.1% cost per switch. "Both ways" bets on a fall after a sell; "long only" goes to cash.

| | Bitcoin from 2019: yearly return | Worst fall | SPY from 2003: yearly return | Worst fall |
|---|---|---|---|---|
| Biquaternion, both ways | -1.8% | -82% | 0.3% | -50% |
| Biquaternion, long only | 30.3% | -56% | 6.4% | -28% |
| Quaternion, long only | 39.5% | -53% | 5.8% | -34% |
| Ordinary LSTM, long only | 27.6% | -69% | 6.8% | -30% |
| Plain vote of the eight ideas, long only | 37.1% | -62% | 8.9% | -34% |
| Just holding | 37.5% | -77% | 11.1% | -55% |

The timing was not better than luck: the same trades slid along the price history did as well 21% of the time on Bitcoin and 47% on SPY. Winning often did not help either. On SPY, 88% of the long-only trades made money, yet they earned less than holding, because the money sat in cash during rises.

The app's Signals page shows it as "Eight-rule biquaternion", for BTC-USD and SPY. Days after the test use the networks from the last test period, which are saved in `saved_models/rules_oscillator/`.

### An oscillator driven by anomalies

`anomaly_oscillator.py` turns unusual days into buy and sell signals. It follows the framework of Cansev and Canbolat, [Cognitive Machine Learning for Operational Technology (OT) Security](https://doi.org/10.1109/ACCESS.2026.3720760) (IEEE Access, 2026), which finds attacks in industrial network traffic:

1. **Inputs.** 14 daily values, such as the size of the move, the range, the volume and the trend, all relative to what is usual for that asset.
2. **Anomaly score.** A denoising autoencoder learns to redraw normal days only. What it can't redraw is an anomaly.
3. **Direction.** A stacked LSTM reads the autoencoder's inner values for the last 10 days and says whether the price should do better or worse than usual over the next five.
4. **Signal.** Direction times anomaly strength, from -1 to 1. Above 0.3 is a buy, below -0.3 a sell, and a trade closes five days after its last signal.

Markets have no labelled attacks, so some parts differ from the paper. A normal day is one without an unusual move, range or volume. The label is the direction that followed. How much the anomaly counts is picked by return per unit of risk on past days, not by F1. The inner layer has 8 values instead of 32, because with 14 inputs 32 could simply copy them. Anomalies are rare, so one model learns from seven coins together and another from six funds.

`python anomaly_oscillator.py` trains 64 sets of networks in about 8 minutes, with a progress bar; `--summary` prints the saved results. It needs about 0.5 GB of memory for each of its 12 workers (`--workers`). All trades are on days the networks never saw, after a 0.1% cost per switch.

| Yearly return (worst fall) | Bitcoin from 2019 | Seven coins from 2019 | SPY from 2003 | Six funds from 2003 |
|---|---|---|---|---|
| Anomaly oscillator, both ways | 15.4% (-77%) | 35.3% (-44%) | -2.3% (-65%) | -1.4% (-65%) |
| Anomaly oscillator, long only | 34.6% (-41%) | 40.1% (-35%) | 0.6% (-40%) | 2.4% (-43%) |
| Without the anomaly score, long only | 35.7% (-48%) | 48.7% (-38%) | 2.6% (-35%) | 3.7% (-33%) |
| Without the autoencoder, long only | 35.6% (-63%) | 28.2% (-56%) | 5.6% (-31%) | 5.5% (-30%) |
| Against abnormal moves, long only | -11.3% (-67%) | 8.0% (-39%) | 2.4% (-24%) | 1.7% (-29%) |
| Just holding | 37.5% (-77%) | 50.3% (-77%) | 11.1% (-55%) | 10.3% (-56%) |
| Luck does as well as the oscillator, both ways | 29% | 3% (passes) | 96% | 76% |

- **It finds anomalies.** The most unusual Bitcoin days include 12 March 2020, the Covid crash. The score separates abnormal from normal days well (0.91 on coins and 0.82 on funds, where 0.5 is chance).
- **It does not know what comes next.** On abnormal days, its direction was right about as often as chance: 0.50 on coins and 0.52 on funds. On made-up prices with a planted link the same networks reached 0.66 to 0.74, so they can find one when it is there.
- **The pass on coins did not last.** Checked after seeing the results: it holds without any single coin, but comes from 2019 to 2021. From 2022 on, luck does as well 60% of the time.
- **The anomaly score did not clearly help.** Trading with it or without it made no difference beyond chance, on coins or on funds.
- **Going against abnormal moves on funds is the one lead.** Buying after an unusual drop and selling after an unusual rise needs no trained direction. Luck did as well only 1% of the time, and both halves of the years agree. But it earned about 4% a year before costs and 1.2% after, so it is not worth trading as it is.

The app doesn't use this direction. It keeps the anomaly score and takes the direction from momentum, as described next. Days after the test use the networks from the last test period, saved in `saved_models/anomaly_oscillator/`.

### Momentum for direction, anomalies for size

`momentum_sizing.py` keeps the anomaly score only to say how far the price may move, and lets momentum say which way:

- **Direction.** The rise or fall over the last 1, 3 and 12 months, each compared with the asset's usual moves and averaged. Nothing is trained or tuned.
- **Size.** How large the move over the next five trading days should be after a day this unusual, learned every day from past days only.
- **Signal.** Direction times size, from -1 to 1, with the same buy, sell and closing rules as above.

`python momentum_sizing.py` tests it in under a minute, on the same days as the anomaly oscillator, after costs:

| Yearly return (worst fall) | Bitcoin from 2019 | Seven coins from 2019 | SPY from 2003 | Six funds from 2003 |
|---|---|---|---|---|
| Momentum sized by anomalies, both ways | 22.9% (-41%) | 41.0% (-49%) | -0.1% (-38%) | -0.6% (-44%) |
| Momentum sized by anomalies, long only | 30.9% (-38%) | 51.4% (-36%) | 2.4% (-19%) | 2.2% (-14%) |
| Momentum alone, long only | 28.7% (-39%) | 45.8% (-36%) | 2.3% (-18%) | 2.1% (-12%) |
| Smaller signal when big moves are expected, long only | 27.8% (-40%) | 41.7% (-45%) | 2.9% (-18%) | 2.5% (-12%) |
| Just holding | 37.5% (-77%) | 50.3% (-77%) | 11.1% (-55%) | 10.3% (-56%) |
| Luck does as well, both ways | 18% | 5% | 97% | 91% |

- **On coins it is promising, not proven.** Long only earned as much as holding with less than half the worst fall, also when 2021 or Dogecoin is left out (checked after seeing the results). But it was in the market only 22% of the time, which limits losses by itself.
- **The luck test above was too strict on coins.** It counts slides of only a few days, and for a rule this slow those are nearly the same trades. Leaving out slides shorter than 5% of the days, luck does as well as the long-only version less than 0.1% of the time on coins, and 4% without 2021. On funds nothing changes (81%).
- **On funds it does not work.** It lost far less than holding, but earned only about a fifth as much, and the timing was no better than luck.
- **The sizing was not shown to improve the trades.** The gain over momentum alone could be chance on both groups.
- **Unusual days do bring bigger moves.** After the most unusual tenth of days, the next five days moved 1.25 times as much as usual on coins and 1.43 times on funds. Still, the score did not make the expected move clearly more accurate for a typical day, because single moves vary so much.

These days have now been used for several tests, so another idea will look good on them sooner or later by luck.

The app's Signals page shows it as "Momentum and anomalies" for all 13 assets, with the expected move and how unusual each day was.

### Does another time scale work better?

Not shown. `python timescales.py` compares 20 versions of that signal in under a minute: momentum over 1 to 4 weeks (short), 1 to 3 months (medium), 1 to 12 months (mixed, as in the app) or 6 to 12 months (long), trades that stay open for 1, 5 or 20 trading days after the last signal, and the same on weekly candles. A buy holds the asset and a sell goes to cash, after costs.

| Yearly return (worst fall) | Coins, 1 day | Coins, 5 days | Coins, 20 days | Funds, 1 day | Funds, 5 days | Funds, 20 days |
|---|---|---|---|---|---|---|
| Short | 38.1% (-29%) | 56.0% (-30%) | 58.4% (-50%) | -3.1% (-56%) | 0.8% (-25%) | 4.6% (-19%) |
| Medium | 50.1% (-40%) | 53.5% (-47%) | 48.0% (-61%) | 0.0% (-19%) | 2.2% (-15%) | 5.1% (-17%) |
| **Mixed (the app)** | 35.9% (-39%) | **51.4% (-36%)** | 41.2% (-53%) | -0.5% (-18%) | **2.3% (-14%)** | 4.4% (-18%) |
| Long | 28.9% (-52%) | 41.4% (-53%) | 41.7% (-57%) | 2.4% (-21%) | 4.2% (-19%) | 5.3% (-24%) |

Just holding made 51.4% (-77%) on the seven coins and 10.3% (-56%) on the six funds.

- **No version clearly beats the app's.** The best on coins, short with 20 days, looks this much better by luck 91% of the time when 19 others are tried. On funds the closest is 15%.
- **Weekly candles were worse on coins:** 18% to 37% a year, against 29% to 58% on daily ones. On funds they made no clear difference.
- **Coins favour faster signals and funds slower ones.** On coins, eight versions had better timing than luck, counting the best of all 20: all with short, medium or mixed momentum that trade for five days or a week at most. No version with long momentum did.
- **On funds no time scale works.** All 20 earned about half of holding or less, and none had better timing than luck.
- **Early winners were only partly later winners:** the order of the versions in the first and second half of the years agreed by 0.34 on coins and 0.70 on funds (1 is the same order).

### A log of the momentum signals on coins

The rule behind "Momentum and anomalies" was fixed on 31 December 2026 in `momentum_log.py`, and only decisions from that day's close on count, because the old prices have been used for too many tests.

```bash
python momentum_log.py
```

It adds every finished day of the seven coins to `momentum_log.csv`: the signal, the position and the expected move. It then shows the newest signals, the trades and the result so far. It needs no schedule, because it catches up on what it missed, and what is logged never changes. The networks and old scores it needs are frozen in `momentum_log_rule.npz`, so training again elsewhere doesn't affect it. Keep both files. The project's tests fail if the rule is changed.

It gives one verdict, after 31 December 2031. The rule works if buying and going to cash earned more, after costs, than holding the same average amount all the time, and fewer than 5% of slides do as well. If the edge of the past years is real, five years find it about 73% of the time, against 45% for two years. A rule that knows nothing passes about 7% of the time.

The log is a record of a test, not trading advice.

### Three indicators within a few months

`python long_patterns.py` looks for longer-term patterns in about a minute. Ten indicators each have an up and a down event, such as a new 52-week high or low. A pattern is three events of different indicators within one or three months, judged on the price over the next three or six months. That makes 3,840 patterns, so many look good by luck.

It searches early years only (seven stock indexes from 1950 to 1999, seven coins to 2021), keeps the ten strongest sets, and tests those on the later years. A pattern passes if fewer than 5% of slides do as well, counting the best of the ten, and it points the same way in the other group.

**Stocks: none passed.** All ten pointed the same way after 2000, but the gaps were small. The nearest miss was a new 52-week high, a cross above the 200-day average and a close above the upper Bollinger band within three months: 1.8% better than usual over the next three months (6% luck). On ten indexes left out of the search the gap was 0.2% over the same years.

**Coins: five passed, but none survived a closer look.** All five include a jump in volatility, to 1.5 times its usual level.

| Coin pattern, on later years | Separate moments | Gap to usual | Gap on ten unused coins |
|---|---|---|---|
| Volatility jump + below lower Bollinger band + MACD crosses down, next 6 months | 5 | +10.7% | 0.0% |
| Volatility jump + below lower Bollinger band + above 50-day average, next 6 months | 5 | +17.1% | -5.3% |
| Volatility jump + below lower Bollinger band + MACD crosses up, next 6 months | 6 | +5.4% | -4.7% |
| Volatility jump + above 50-day average + MACD crosses up, next 3 months | 15 | +5.8% | -1.0% |
| Volatility jump + above 50-day average + above upper Bollinger band, next 3 months | 15 | +3.0% | +0.4% |

- **Few real examples.** Coins jump together, so 29 to 34 cases over six months come from only 5 or 6 separate moments. The luck check cannot be precise with so few.
- **The third indicator adds little.** In four of the five, two of the three events did as well or better on the later years. For the six-month patterns, the volatility jump alone came close.
- **They did not repeat** on the ten unused coins over the same years, although coins move together, which should have made that easy.

### A log of panic drops

The simplest lead from that search was a panic drop in coins: volatility jumps and the close falls below its lower Bollinger band, within 30 days of each other. Old prices have been searched too often to prove it, so the rule was fixed on 30 December 2026 in `panic_log.py`, and only signals from 31 December 2026 on count.

```bash
python panic_log.py
```

It checks 17 coins, adds new signals to `panic_log.csv`, and fills in the price 30, 90 and 180 days after each one. It needs no schedule: whenever it runs, it catches up on what it missed. Logged signals and prices are never changed. The project's tests fail if the rule is changed, because that would restart the test.

It gives one verdict, when ten separate moments are complete. Coins drop together, and the 17 coins had only 8 separate moments from 2022 to 2026, so that will probably take six years or more. In those years, prices after a panic drop were about the same as usual: 0.9% better over 180 days.

The log is a record of a test, not trading advice.

## Likely Range and Risk

The app's Risk page answers two questions for any coin or share with about three years of prices: how far may the price move next, and does a slow trend rule say to hold or stay in cash? The code is in `risk_plan.py`. `python risk_verdict.py` tests both on 13 assets in about 30 seconds.

**Likely range.** The expected high and low above are averages, so the price often passes them. This range compares past forecasts with what followed and stretches them until the price stayed inside 80% of the time, for the next day and the next week. It says nothing about direction.

| Asset | Next day inside | Next week inside |
|---|---|---|
| Bitcoin | 80.5% | 81.4% |
| SPY | 79.9% | 80.1% |
| 11 others, lowest to highest | 79.3% to 81.2% | 78.5% to 81.9% |

Single years varied more: 74% to 85% for a day and 70% to 91% for a week on Bitcoin and SPY. For the next day, the forecast gave a better range than past moves alone on all 13 assets. For the week it was better on 8, and not clearly better on Bitcoin.

**Would the anomaly score make it better?** No, so the app doesn't use it. `python anomaly_range.py` widens or narrows the forecast by how unusual today was, using the score of the anomaly oscillator above, and compares both ranges on the same days (coins from 2020, funds from 2004). It takes under a minute. The rule was fixed first: better on coins and on funds, each with a 95% interval below zero, and better on at least 10 of the 13 assets.

| Change in range score (below zero is better) | Next day | Next week |
|---|---|---|
| Anomaly score, seven coins | +0.1% (-0.1 to +0.2) | -0.4% (-0.7 to -0.1) |
| Anomaly score, six funds | 0.0% (-0.2 to +0.2) | +0.1% (0.0 to +0.2) |
| Rank of today's plain range, seven coins | 0.0% (-0.1 to +0.2) | -1.4% (-1.8 to -0.9) |
| Rank of today's plain range, six funds | 0.0% (-0.1 to +0.2) | -0.1% (-0.3 to 0.0) |

The forecast already knows how far the price moved in the last 1, 7 and 30 days, which seems to cover most of what makes a day unusual. For the week ahead on coins the score helped slightly, but simply ranking today's high-to-low range within its last year helped more, so no autoencoder is needed. That simpler version failed the rule too, because it did not clearly help on funds.

**Trend rule.** Hold above the 200-day average, otherwise stay in cash. It limits losses; it does not raise returns.

| | Yearly return, just holding | Trend rule | Worst fall, just holding | Trend rule |
|---|---|---|---|---|
| SPY from 1995 | 10.5% | 7.6% (8.1% with interest on cash) | -55% | -31% |
| QQQ | 13.8% | 8.3% | -53% | -33% |
| IWM | 9.8% | 4.8% | -59% | -31% |
| EFA | 6.4% | 4.2% | -61% | -30% |
| EEM | 5.7% | 2.6% | -66% | -48% |
| EWJ | 4.9% | 1.0% | -59% | -56% |
| Bitcoin from 2016 | 53.0% | 56.2% | -83% | -70% |

On SPY, the same amounts held at other times fell as little only 1% of the time. On Bitcoin that was 28%, so it could be luck, and on XRP and BNB the rule's worst fall was larger than holding's.

Holding less when the forecast expects bigger moves was tested as well. It did not limit losses by itself, and added little to the trend rule while costing some return, so the app leaves it out.

## Training and Tests

`python main.py` trains a model from the command line. Models predict the **next close**, and results are always compared with a baseline that simply repeats the current close. Models saved before this target was introduced are refused and need retraining, and so are LSTMs trained while their market context ran a day late.

Run the offline tests with:
```bash
python -m unittest discover tests
```
