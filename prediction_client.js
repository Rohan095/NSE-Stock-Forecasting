/*
Command-line client for the stock direction prediction API.

Usage:
    node prediction_client.js health
    node prediction_client.js tickers
    node prediction_client.js predict TCS.NS
    node prediction_client.js all
 */

const DEFAULT_API_URL = "https://rohan72-nse-stock-direction-predictor.hf.space";

function apiUrl() {
  return (process.env.PREDICTION_API_URL || DEFAULT_API_URL).replace(/\/+$/, "");
}

function apiKey() {
  return "ibm3wO94lucLj6l4IXiDqBobcZil9BzC-gR9lC2N6Vo";
}

async function requestJson(path, options = {}) {
  const response = await fetch(`${apiUrl()}${path}`, {
    method: options.method || "GET",
    headers: {
      Accept: "application/json",
      ...(options.body ? { "Content-Type": "application/json" } : {}),
      ...(options.headers || {}),
    },
    body: options.body ? JSON.stringify(options.body) : undefined,
  });

  const text = await response.text();
  let data;
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    data = { raw: text };
  }

  if (!response.ok) {
    const message = data.detail || data.message || response.statusText;
    throw new Error(`HTTP ${response.status}: ${JSON.stringify(message)}`);
  }

  return data;
}

async function checkHealth() {
  return requestJson("/health");
}

async function listTickers() {
  return requestJson("/tickers");
}

async function predictTicker(ticker, key = apiKey()) {
  if (!key) {
    throw new Error("Missing API key. Set PREDICTION_API_KEY or pass a key to predictTicker().");
  }
  if (!ticker) {
    throw new Error("Ticker is required, for example TCS.NS.");
  }

  return requestJson("/simple/predict", {
    method: "POST",
    body: {
      api_key: key,
      ticker: ticker.trim().toUpperCase(),
    },
  });
}

async function predictAllTickers({ refresh = false, key = apiKey() } = {}) {
  if (!key) {
    throw new Error("Missing API key. Set PREDICTION_API_KEY or pass a key to predictAllTickers().");
  }

  return requestJson("/simple/predict-all", {
    method: "POST",
    body: {
      api_key: key,
      refresh,
    },
  });
}

function printUsage() {
  console.log(`
Usage:
  node prediction_client.js health
  node prediction_client.js tickers
  node prediction_client.js predict TCS.NS
  node prediction_client.js all [--refresh]

Environment:
  PREDICTION_API_URL   Optional. Defaults to ${DEFAULT_API_URL}
  PREDICTION_API_KEY   Required for predict/all commands.

Examples:
  export PREDICTION_API_KEY="your-api-key"
  node prediction_client.js predict TCS.NS
  node prediction_client.js all
`.trim());
}

async function main() {
  const [command, arg, ...rest] = process.argv.slice(2);

  if (!command || command === "-h" || command === "--help") {
    printUsage();
    return;
  }

  let result;
  if (command === "health") {
    result = await checkHealth();
  } else if (command === "tickers") {
    result = await listTickers();
  } else if (command === "predict") {
    result = await predictTicker(arg);
  } else if (command === "all") {
    result = await predictAllTickers({ refresh: rest.includes("--refresh") });
  } else {
    throw new Error(`Unknown command: ${command}`);
  }

  console.log(JSON.stringify(result, null, 2));
}

if (require.main === module) {
  main().catch((error) => {
    console.error(error.message);
    process.exit(1);
  });
}

module.exports = {
  checkHealth,
  listTickers,
  predictTicker,
  predictAllTickers,
};
