# JAR: employee attrition, compared honestly

Which employees are likely to leave, and does deep learning help? This project compares simple and neural models on a table of **fictional** HR data, reads the results through Job Embeddedness Theory, and serves the chosen model in a small web demo.

**Short answer:** logistic regression ties with the best neural network (AUC 0.837 vs 0.843 in cross-validation). On unseen rows the final model scores **AUC 0.80** and finds 21 of 47 leavers, with 21 of its 33 flags correct.

> A research and learning project. Do not use it to make decisions about real people.

![Model comparison](results/e1_models.png)

## What is inside

| Part | What it does |
|---|---|
| [Experiments, results and conclusions](docs/EXPERIMENTS.md) | Seven experiments with a fixed protocol |
| `jar/experiments.py` | Reproduces every number and figure |
| `jar/models.py` | Logistic regression, random forest, gradient boosting, MLP, autoencoder, feature attention network |
| `jar/app.py` | Web page and JSON API for the final model |
| `tests/` | Data, leakage, input checking and demo tests |

```mermaid
flowchart LR
    A[data.csv<br/>first 1,470 rows] --> B[80% development]
    A --> C[20% held out]
    B --> D[5-fold x 3 cross-validation<br/>E1 to E6]
    D --> E[choose model and threshold]
    E --> F[one test on held-out rows<br/>E7]
    C --> F
    E --> G[web demo and API]
```

## Findings

- The neural networks gave no meaningful gain on this small table.
- An autoencoder representation made results clearly worse (AUC 0.754).
- Dropping age, gender and marital status cost about 0.005 AUC, so the final model does not use them.
- Of the three embeddedness groups, removing the Fit columns hurt most.
- 500 rows in the data file carry no usable signal (AUC 0.48) and are excluded.

## Run the demo

```bash
git clone https://github.com/Jainparth22/JAR.git
cd JAR
pip install -r requirements-app.txt
python -m jar.app
```

Open http://127.0.0.1:5057. On Windows `gunicorn` installs but is only used on Linux.

API:

```bash
curl -X POST http://127.0.0.1:5057/api/assess -H "Content-Type: application/json" -d '{"OverTime": "Yes", "MonthlyIncome": 2500}'
```

Docker:

```bash
docker build -t jar-demo .
docker run -p 8000:8000 jar-demo
```

## Run the experiments and tests

TensorFlow needs Python 3.12 or older; on newer versions the neural models are skipped.

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -t .
python -m jar.experiments            # everything, 30 to 40 minutes on a laptop CPU
python -m jar.experiments --no-deep  # without the neural models
```

## Changes from earlier versions

Earlier versions reported results that did not hold up, including a reinforcement learning retention agent that learned from random numbers. The details are in [the experiment report](docs/EXPERIMENTS.md#what-happened-to-the-earlier-version). The agent, the old notebooks and saved models, and third-party papers and transcripts have been removed from the current version. Papers are now [cited](docs/REFERENCES.md).

## Background notes

`docs/notes/` holds planning notes written while exploring the idea. They describe plans, not this code.

## Credits and use

Developed by Parth Jain and collaborators. Academic and research use.
