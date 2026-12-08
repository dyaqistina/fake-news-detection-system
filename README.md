# Fake News Detection Dashboard — Deployment Copy

This is a deployment-ready copy of the Streamlit dashboard.

## Files included
- `app.py`: Streamlit dashboard entry point
- `text_utils.py`: preprocessing function required by the saved model
- `models/best_model.joblib`: saved best model (Support Vector Machine)
- `models/metadata.json`: model and dataset metadata
- `results/`: precomputed model metrics and confusion matrices
- `requirements.txt`: pinned Python dependencies

The original WELFake dataset and local `.venv` are not needed to run the deployed dashboard.
The dashboard reads the precomputed evaluation CSV files and loads the saved best model.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy
1. Upload the contents of this folder to a GitHub repository.
2. In Streamlit Community Cloud, create an app from that repository.
3. Set the entrypoint file to `app.py`.
4. In Advanced settings, select Python 3.12.
5. Deploy.

Keep `text_utils.py` in the repository because the saved scikit-learn pipeline references its preprocessing function.
