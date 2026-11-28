import os

import gradio as gr
import httpx

FEATURE_COLUMNS = [f"feature_{i:02d}" for i in range(1, 14)]


API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8001"
).rstrip("/")


def request_prediction(*values):
    """Send applicant features to the FastAPI backend."""

    if len(values) != len(FEATURE_COLUMNS):
        raise gr.Error("Incorrect number of input features.")

    payload = dict(zip(FEATURE_COLUMNS, values))

    try:
        response = httpx.post(
            f"{API_URL}/predict",
            json=payload,
            timeout=30.0
        )

        response.raise_for_status()
        result = response.json()

        return (
            result["approval_status"],
            result["approval_probability"],
            result["rejection_probability"]
        )

    except httpx.ConnectError:
        raise gr.Error("Cannot connect to the prediction API.")

    except httpx.TimeoutException:
        raise gr.Error("The prediction request timed out.")

    except httpx.HTTPStatusError as error:
        raise gr.Error(
            f"Prediction failed: HTTP {error.response.status_code}"
        )

    except httpx.RequestError:
        raise gr.Error("Unable to communicate with the API.")


def build_interface():
    with gr.Blocks(title="Credit Card Approval Prediction") as demo:

        gr.Markdown(
            """
            # Credit Card Approval Prediction

            An end-to-end machine learning application powered by
            an optimised Gradient Boosting classifier.

            Enter the applicant's features to generate a prediction.

            **Disclaimer:** This application is for educational
            purposes only and must not be used for actual lending decisions.
            """
        )

        with gr.Row():
            with gr.Column():
                gr.Markdown("### Applicant features")

                feature_01 = gr.Dropdown(
                    ["a", "b"], label="Feature 01", value="b"
                )
                feature_02 = gr.Number(
                    label="Feature 02", value=30.83
                )
                feature_03 = gr.Number(
                    label="Feature 03", value=0
                )
                feature_04 = gr.Dropdown(
                    ["u", "y", "l"], label="Feature 04", value="u"
                )
                feature_05 = gr.Dropdown(
                    ["g", "p", "gg"], label="Feature 05", value="g"
                )
                feature_06 = gr.Dropdown(
                    ["c", "q", "w", "ff", "i", "aa", "k",
                     "m", "cc", "x", "e", "d", "j", "r"],
                    label="Feature 06",
                    value="w"
                )
                feature_07 = gr.Dropdown(
                    ["v", "h", "ff", "bb", "z", "j", "dd", "n", "o"],
                    label="Feature 07",
                    value="v"
                )

            with gr.Column():
                gr.Markdown("### Additional features")

                feature_08 = gr.Number(
                    label="Feature 08", value=1.25
                )
                feature_09 = gr.Dropdown(
                    ["t", "f"], label="Feature 09", value="t"
                )
                feature_10 = gr.Dropdown(
                    ["t", "f"], label="Feature 10", value="t"
                )
                feature_11 = gr.Number(
                    label="Feature 11", value=1
                )
                feature_12 = gr.Dropdown(
                    ["g", "s", "p"], label="Feature 12", value="g"
                )
                feature_13 = gr.Number(
                    label="Feature 13", value=202
                )

        predict_button = gr.Button(
            "Generate Prediction",
            variant="primary"
        )

        gr.Markdown("### Prediction results")

        with gr.Row():
            status = gr.Textbox(
                label="Predicted approval status",
                interactive=False
            )
            approval = gr.Number(
                label="Approval probability (0–1)",
                interactive=False
            )
            rejection = gr.Number(
                label="Rejection probability (0–1)",
                interactive=False
            )

        predict_button.click(
            fn=request_prediction,
            inputs=[
                feature_01, feature_02, feature_03,
                feature_04, feature_05, feature_06,
                feature_07, feature_08, feature_09,
                feature_10, feature_11, feature_12,
                feature_13
            ],
            outputs=[status, approval, rejection]
        )

    return demo


if __name__ == "__main__":
    demo = build_interface()

    demo.launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        share=False
    )