# SMS Spam Detection API

A small FastAPI service that classifies English SMS messages as `spam` or
`not_spam`, with a Streamlit interface and MLflow experiment tracking and model
registry. The model combines TF-IDF and logistic regression in one saved
scikit-learn pipeline. Practical Task 7 adds scheduled batch prediction using
SQLite and the same saved model.

## Start everything with Docker Compose

Start Docker Desktop. Stop any old API container and local API, Streamlit, or
MLflow servers using ports 8000, 8501, or 5000. From this project folder, run:

```powershell
docker compose up --build
```

This starts all four services; no Python environment activation or separate
terminals are needed:

| Service | URL |
| --- | --- |
| Streamlit interface | http://localhost:8501 |
| FastAPI / Swagger | http://localhost:8000/docs |
| MLflow dashboard | http://localhost:5000 |
| Batch prediction worker | No web page; runs every five minutes |

Streamlit calls the API through the Compose network. It waits for the API's
health check before starting.

On the first startup, MLflow downloads the UCI dataset and trains/registers a
model so the dashboard includes an experiment, metrics, artifacts, and a model
version. This requires internet and may take a minute. A successful setup is
marked in its persistent Docker volume, so later starts do not retrain.
MLflow's database and artifacts survive `docker compose down` and are separate
from the existing Windows `mlflow.db` and `mlruns/`; local history is preserved.
The API serves the `model.joblib` included when the image was built. Model
registration does not automatically replace the API's model.

For later starts without code changes, use `docker compose up`. To run in the
background, use `docker compose up -d`. Check services with `docker compose ps`
and logs with `docker compose logs`. To stop them:

```powershell
docker compose down
```

Rebuild with `docker compose up --build` after changing code or `model.joblib`.
To log another training run in the Docker MLflow instance:

```powershell
docker compose exec mlflow python /app/train.py
```

This registers another version; the API continues serving its built-in model.

## Practical Task 7: batch prediction pipeline

`batch_predict.py` reads queued messages from SQLite, loads `model.joblib`,
predicts all pending messages in one model call, and stores the results back in
SQLite. It runs directly against the database, independently of the web API.
SQLite and the scheduler are part of Python's standard library; no additional
packages or external database server are required.

### Database tables

| Table | Columns |
| --- | --- |
| `input_data` | `id` (primary key), `message` (text feature) |
| `predictions` | `id` (primary/foreign key to input), `prediction`, `prediction_timestamp` |

The message is the model's single raw feature. Its TF-IDF transformation remains
inside the saved pipeline. A prediction's `id` matches its input's `id`.
Timestamps use UTC with an explicit `+00:00` offset. Only inputs without a
prediction are processed. Previously predicted inputs should be left unchanged;
insert a new input row for a new or edited message.

Each batch uses one transaction. A failure rolls back all predictions from that
batch, leaving inputs pending for retry. A write lock and the prediction primary
key prevent overlapping runs from producing duplicate results.

### Run with Docker Compose

The existing `docker compose up --build` command also starts the `batch` worker.
It creates `/batch/batch.db` in a persistent `batch-data` volume. On startup, it
adds two sample messages only if the input table is empty and processes pending
messages immediately. Python's `sched` scheduler then waits 300 seconds after
each completed run before the next run. It logs failures and retries pending
inputs on the next scheduled run. The worker must remain running for scheduling.
The database survives `docker compose down`; the worker needs no internet or
running API, Streamlit, or MLflow service to make predictions.

Show the stored inputs, results, and timestamps:

```powershell
docker compose exec batch python batch_predict.py --show
```

In Streamlit, enter a message and click **Check message**. The API returns an
immediate prediction and automatically saves the message in `input_data` for
batch processing. The UI stays simple: a message box, one button, and the result.
No separate queueing action is required. All successful `POST /predict` calls,
including Swagger requests, save their input this way.

The saved input initially has `pending` status. The scheduled worker later
predicts it again and stores the batch result and UTC timestamp in `predictions`.
The immediate response itself is not stored in that table. Inspect pending and
completed rows with the `--show` command below or `GET /batch` in Swagger.

You can also queue a new message from the terminal:

```powershell
docker compose exec batch python batch_predict.py --add "Are we meeting tomorrow?"
```

Use `--add` more than once to queue several messages. Run `--show` immediately
after adding to see a pending row with null prediction fields. Wait for the next
five-minute cycle, or trigger a batch manually:

```powershell
docker compose exec batch python batch_predict.py
docker compose exec batch python batch_predict.py --show
docker compose logs batch
```

For a faster classroom demonstration, change the batch command's `--interval`
value in `compose.yaml` from `300` to `10`, then run `docker compose up -d batch`.
The worker will pick up newly queued messages automatically every ten seconds.
Restore `300` afterward for the normal five-minute schedule.

### Run locally (PowerShell)

After installing `requirements.txt`, use:

```powershell
.\.venv\Scripts\python.exe batch_predict.py --seed-demo
.\.venv\Scripts\python.exe batch_predict.py --show
.\.venv\Scripts\python.exe batch_predict.py --add "Are we meeting tomorrow?"
.\.venv\Scripts\python.exe batch_predict.py --watch
```

By default, local execution uses `batch.db` beside the script, separate from the
Docker volume. Set `BATCH_DB_PATH` to select another database file. `--watch`
keeps running; without it the script performs one batch and exits. Use
`--watch --interval 10` for a short local demonstration. Stop it with Ctrl+C.

### Verify the pipeline

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The tests use temporary databases and the real saved model. They verify labels,
UTC timestamps, processing only new rows, restart-safe sample insertion,
transaction rollback/retry, concurrent runs, and rejection of blank messages.
An integration test starts the scheduler with a one-second interval, queues an
additional input after its first run, and verifies automatic processing.
Another starts the real API and scheduler and verifies that Streamlit's single
button returns an immediate prediction, automatically saves the input, and the
worker subsequently fills its batch prediction. Blank inputs and UI reruns do
not create input rows.

## Run locally (PowerShell)

Use Python 3.12. From the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe -m uvicorn main:app --reload
```

Training downloads the dataset into `data/` on the first run, removes duplicate
messages, and uses an 80/20 stratified split with random seed 42. It prints test
accuracy, precision, recall, and F1, then saves `model.joblib`. Only the training
set is used to fit the pipeline. The API loads the saved pipeline once at startup.
The included model allows running the API without retraining.

Test results for the included model (4,128 training / 1,032 test messages):

| Metric | Result |
| --- | --- |
| Accuracy | 97.6% |
| Spam precision | 88.1% |
| Spam recall | 93.0% |
| Spam F1 | 90.5% |

Open http://localhost:8000/docs to try the endpoints:

- `GET /`: returns `{"message": "ML API is running"}`.
- `POST /predict`: accepts `{"message": "Are we still meeting at six?"}`
  and returns a prediction such as `{"prediction": "not_spam"}`. It also
  automatically saves the message for scheduled batch processing.
- `POST /batch`: accepts the same message, saves it for scheduled inference, and
  returns HTTP 202 with its `id` and `pending` status.
- `GET /batch`: lists queued inputs with their status, predictions, and timestamps.

Example PowerShell request:

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict -ContentType 'application/json' -Body '{"message": "Are we still meeting at six?"}'
```

Missing, empty, or whitespace-only messages return HTTP 422.

## Streamlit interface

Keep the API running on port 8000. Open a second terminal in the project folder:

```powershell
.\.venv\Scripts\python.exe -m streamlit run frontend.py
```

Open http://localhost:8501, enter a message, and click **Check message**. The page
sends the message to FastAPI and displays **Spam** or **Not spam**. Empty input
shows a warning; if the API is unavailable, the page shows an error.

Each successful check automatically saves its message for the batch worker.
Queue status and batch results are available through Swagger's `GET /batch` or
the `--show` command, keeping these controls out of the user-facing interface.
When running locally, the API and worker use the same default `batch.db` beside
the scripts. When running with Compose, both share the persistent `batch-data`
volume. Run the worker with
`python batch_predict.py --watch` if using local Python rather than Compose.

## MLflow tracking and model registry

Each `train.py` run creates a run in the `sms-spam` experiment and logs:

- Parameters: vectorizer, C, class weight, maximum iterations, random seed,
  and test fraction.
- Test metrics: accuracy, spam precision, spam recall, and spam F1.
- Artifacts: `model.joblib` and the MLflow model with an input example/signature.

The pipeline is registered as **sms-spam-classifier**. MLflow assigns version 1
on its first registration and increments the version on subsequent training runs.
Tracking metadata and the registry are saved locally in `mlflow.db`; model
artifacts are saved in `mlruns/`. These generated files are excluded from Git.
After cloning, run `train.py` to create your own experiment and registered model.

To inspect the runs and registered versions, open a third terminal in the project
folder:

```powershell
.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Open http://localhost:5000. Select **Experiments > sms-spam** to view the logged
run, or **Models > sms-spam-classifier** to view its versions. The API continues
to use the local `model.joblib` written by training. Restart the API after
retraining so it loads the updated model.

## Run only the API with Docker

Install and start Docker Desktop, then run from the project folder:

```powershell
docker build -t sms-spam-api .
docker run --rm -p 8000:8000 sms-spam-api
```

Use the same URLs and request above. Stop the local server before running the
container on port 8000. The image includes the saved model and needs no dataset
download or training at startup. For all four services together, use Docker
Compose as described above.

Local verification passed for both endpoints, `/docs`, invalid input, Streamlit
predictions and error handling, MLflow parameters/metrics/artifacts, and registered
model loading and predictions. Both Streamlit and MLflow web pages were checked.
The standalone API image was built and started successfully by the user.
Compose configuration and startup-shell syntax, the frontend's configurable API
connection, and isolated MLflow training/registration/artifact downloads passed
local checks. The full Compose stack still needs verification in Docker Desktop;
Docker was unavailable in the editing environment.

## Dataset

Almeida, T. & Hidalgo, J. (2011). *SMS Spam Collection*. UCI Machine Learning
Repository. https://doi.org/10.24432/C5CC84

Source: https://archive.ics.uci.edu/dataset/228/sms

License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Training strips surrounding whitespace, removes duplicate messages, and renames
the `ham` label to `not_spam`. This is a demonstration model trained on historical
English SMS data; its test results do not establish performance on other message
types or languages.
