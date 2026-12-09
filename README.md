# BLANT API + edge prediction frontend

Wraps a Dockerized BLANT (Hayes Lab) in a REST API and a browser UI for edge prediction.

## Run
    docker build -t blant -f Dockerfile .            # your existing BLANT image
    docker build -t blant-api -f Dockerfile.api .
    docker run --rm -p 8000:8000 blant-api
    # open http://localhost:8000

Without Docker (edge prediction only; /api/blant needs the BLANT binary):
    pip install -r requirements.txt
    cd app && uvicorn main:app --reload

## Endpoints
| Method | Path | Body | Returns |
|---|---|---|---|
| GET | /api/health | | status, whether BLANT binary exists |
| POST | /api/blant | edgelist, k (3-6), n, mode (f/i/o), sampling | raw BLANT output |
| POST | /api/predict | edgelist, method (incl. `blant_l3`), top | nodes, edges, top-scored missing edges |
| POST | /api/evaluate | edgelist, holdout, seed, top | AUC and hits-in-top-N of each method on hidden edges |

    curl -s localhost:8000/api/predict -H 'Content-Type: application/json' \
      -d '{"edgelist":"a b\nb c\nc d\nd a\na c","method":"graphlet_l3","top":3}'

## Tests
    pip install pytest httpx && python -m pytest tests

## Methods
`common_neighbors`, `jaccard`, `adamic_adar`, `graphlet_l3` are Python (numpy).
`blant_l3` runs BLANT's own predictor (`./blant -p1L -sMCMC -k4 -mp11:11`, from
`blant-predict-example.sh`); it only works inside the Docker image.

## Results
`results/yeast_edge_prediction.csv`: BLANT's bundled yeast network (`networks/syeast.el`,
8,323 edges), 10% of edges hidden, 3 random seeds. BLANT is a sampling method, so
`blant_l3` varies slightly between runs.
