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

## Training and Tests

`python main.py` trains a model from the command line. Models predict the **next close**, and results are always compared with a baseline that simply repeats the current close. Models saved before this target was introduced are refused and need retraining, and so are LSTMs trained while their market context ran a day late.

Run the offline tests with:
```bash
python -m unittest discover tests
```
