---
title: NSE Stock Direction Predictor
emoji: 📈
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
license: mit
---

# NSE Stock Direction Predictor

This Hugging Face Space runs a FastAPI inference server from pretrained artifacts
in `models/`.

Use `train.py` locally to train or refresh the model files. The deployed API
uses `api.py` and `inference.py` only, so startup does not retrain the model.

## FastAPI

Run the API locally with:

```bash
export PREDICTION_API_KEY="replace-with-a-long-random-secret"
uvicorn api:app --host 0.0.0.0 --port 8000
```

On Hugging Face, the API URL is:

```text
https://rohan72-nse-stock-direction-predictor.hf.space
```

Set `PREDICTION_API_KEY` as a Hugging Face Space Secret before using protected
prediction endpoints.

Endpoints:

- `GET /health` - connection and artifact health
- `GET /tickers` - supported tickers
- `GET /predict/TCS.NS` - one ticker prediction
- `GET /predict?ticker=TCS.NS` - one ticker prediction via query param
- `GET /predict-all` - predictions for all configured tickers
- `GET /predict-all?refresh=true` - ignore the batch cache
- `POST /simple/predict` - simple JSON request/response prediction
- `POST /simple/predict-all` - simple JSON request/response batch prediction

Prediction endpoints require either:

```bash
X-API-Key: replace-with-a-long-random-secret
```

or:

```bash
Authorization: Bearer replace-with-a-long-random-secret
```

Example:

```bash
curl -H "X-API-Key: $PREDICTION_API_KEY" \
  http://localhost:8000/predict/TCS.NS
```

Simple request/response example:

```bash
curl -X POST https://rohan72-nse-stock-direction-predictor.hf.space/simple/predict \
  -H "Content-Type: application/json" \
  -d '{"api_key":"your-api-key","ticker":"TCS.NS"}'
```

Website example:

```js
const response = await fetch(
  "https://rohan72-nse-stock-direction-predictor.hf.space/simple/predict",
  {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      api_key: "your-api-key",
      ticker: "TCS.NS"
    })
  }
);

const prediction = await response.json();
```

## End User Client

Share `prediction_client.py` with API users. They do not need the model files.

```bash
export PREDICTION_API_URL="https://your-api-domain.com"
export PREDICTION_API_KEY="key-you-issued-to-this-user"

python prediction_client.py --health
python prediction_client.py --tickers
python prediction_client.py --ticker TCS.NS
python prediction_client.py --all
```

JavaScript users can use `prediction_client.js` with Node.js 18+:

```bash
export PREDICTION_API_KEY="key-you-issued-to-this-user"

node prediction_client.js health
node prediction_client.js tickers
node prediction_client.js predict TCS.NS
node prediction_client.js all
```

If you do not want users to download the model files, deploy this API from a
private server or private repository. A public Hugging Face Space exposes files
in the repo even if the API endpoint itself has a key.

Experimental output only. Not financial advice.
