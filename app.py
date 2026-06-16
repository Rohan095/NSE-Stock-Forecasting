import gradio as gr
import pandas as pd

from inference import TICKERS, missing_artifacts, predict


def rows_from_prediction(result: dict) -> pd.DataFrame:
    rows = []
    for horizon, values in result.items():
        rows.append(
            {
                "horizon": horizon,
                "days": values["horizon_days"],
                "direction": values["direction"],
                "prob_up": values["prob_up"],
                "confidence": values["confidence"],
                "current_price": values["current_price"],
                "predicted_price": values["predicted_price"],
                "predicted_return_pct": values["predicted_return"],
                "low_return_pct": values["low_return"],
                "high_return_pct": values["high_return"],
            }
        )
    return pd.DataFrame(rows)


def run_prediction(ticker: str) -> tuple[pd.DataFrame, str]:
    missing = missing_artifacts()
    if missing:
        return (
            pd.DataFrame(),
            "Missing model artifacts in models/: " + ", ".join(missing),
        )

    try:
        result = predict((ticker or "TCS.NS").strip().upper())
    except Exception as exc:
        return pd.DataFrame(), f"{type(exc).__name__}: {exc}"
    return rows_from_prediction(result), "Prediction complete."


with gr.Blocks(title="NSE Stock Direction Predictor") as demo:
    gr.Markdown(
        "# NSE Stock Direction Predictor\n"
        "Loads pretrained model artifacts and runs inference only. "
        "Experimental output, not financial advice."
    )
    with gr.Row():
        ticker = gr.Dropdown(
            choices=TICKERS,
            value="TCS.NS",
            allow_custom_value=True,
            label="Ticker",
        )
        run = gr.Button("Run prediction", variant="primary")
    table = gr.Dataframe(label="Prediction", wrap=True)
    status = gr.Textbox(label="Status", lines=4)

    run.click(run_prediction, inputs=ticker, outputs=[table, status])


if __name__ == "__main__":
    demo.launch()
