\# Containerizing an ML Prediction Service with Docker, Docker Compose, Docker Hub and DVC



\## 1. Project Overview



This project develops and containerizes a Breast Cancer Prediction API using Machine Learning and modern MLOps practices.



The service uses a Logistic Regression model trained on the Breast Cancer Wisconsin dataset to predict whether a tumor is malignant or benign. The project demonstrates data versioning, reproducible model training, multi-stage Docker builds, API deployment, Redis-based prediction tracking, and publishing container images to Docker Hub.



\## 2. Technologies Used



\- Python 3.10

\- Scikit-learn

\- Pandas and NumPy

\- FastAPI and Uvicorn

\- Docker and Docker Compose

\- Redis

\- DVC (Data Version Control)

\- Git and GitHub

\- Docker Hub



\## 3. Project Structure



```text

MLOps\_Assignment\_02/

├── app/

│   └── main.py

├── data/

│   └── raw/

│       ├── breast\_cancer.csv

│       └── breast\_cancer.csv.dvc

├── training/

│   ├── prepare\_data.py

│   └── train.py

├── models/

├── dvc-remote/

├── wheelhouse/

├── .dvc/

├── .dockerignore

├── .dvcignore

├── .env.example

├── .gitignore

├── Dockerfile

├── Dockerfile.naive

├── docker-compose.yml

├── docker-compose.hub.yml

├── dvc.yaml

├── dvc.lock

├── params.yaml

└── requirements.txt

```



\## 4. Prerequisites



Install the following:



\- Git

\- Python 3.10

\- Docker Desktop with Docker Compose

\- DVC 3.67.1 or compatible version



Install DVC:



```bash

python -m pip install "dvc==3.67.1"

```



\## 5. Clone the Repository



```bash

git clone https://github.com/sheharban333-bit/MLOps\_Assignment\_02.git

cd MLOps\_Assignment\_02

```



\## 6. Restore the Dataset Using DVC



The dataset is managed using DVC. The actual data objects are stored in the repository's local DVC remote.



```bash

dvc pull

```



Verify the dataset:



```bash

python -c "import pandas as pd; df=pd.read\_csv('data/raw/breast\_cancer.csv'); print(df.shape)"

```



\## 7. Train the Machine Learning Model



Install Python dependencies:



```bash

python -m pip install -r requirements.txt

```



Run the DVC pipeline:



```bash

dvc repro

```



View model metrics:



```bash

dvc metrics show

```



The training pipeline evaluates Logistic Regression and Random Forest using stratified cross-validation and selects the model based on malignant-class recall.



\## 8. Build the Docker Images



\### Baseline Docker Image



```bash

docker build -f Dockerfile.naive -t mlops-naive .

```



\### Production Multi-Stage Docker Image



Restore the dataset before building:



```bash

dvc pull

```



Build the production image:



```bash

docker build -f Dockerfile -t mlops-production --build-arg MODEL\_VERSION=1.0.0 --build-arg GIT\_SHA=unknown .

```



\## 9. Run the API Container



```bash

docker run -d --name mlops-api -p 8000:8000 mlops-production

```



Open the interactive API documentation:



http://localhost:8000/docs



Available endpoints:



| Endpoint | Purpose |

|---|---|

| `/health` | API health status |

| `/predict` | Breast cancer prediction |

| `/model/info` | Model information and evaluation metrics |

| `/stats` | Total prediction count |



\## 10. Run with Docker Compose and Redis



Copy the environment template:



```bash

copy .env.example .env

```



Edit `.env` and set your Docker Hub username and other configuration values.



Start the services:



```bash

docker compose up -d --build

```



Check service status:



```bash

docker compose ps

```



View logs:



```bash

docker compose logs -f

```



Stop the services:



```bash

docker compose down

```



Remove services and persistent Redis data:



```bash

docker compose down -v

```



Redis stores the total prediction count. The named volume preserves this count when containers are restarted.



\## 11. Docker Hub Image



Public Docker Hub repository:



https://hub.docker.com/r/sheharbano333/breast-cancer-triage-api



Available tags:



\- `1.0.0`

\- `latest`



Pull the production image:



```bash

docker pull sheharbano333/breast-cancer-triage-api:1.0.0

```



Run it:



```bash

docker run -d --name breast-cancer-api -p 8000:8000 sheharbano333/breast-cancer-triage-api:1.0.0

```



\## 12. Run Using the Published Image



Create a `.env` file using `.env.example`, then start the published image and Redis:



```bash

docker compose -f docker-compose.hub.yml up -d

```



Check the services:



```bash

docker compose -f docker-compose.hub.yml ps

```



Open:



http://localhost:8000/docs



Stop the stack:



```bash

docker compose -f docker-compose.hub.yml down

```



\## 13. Environment Variables



| Variable | Description | Default |

|---|---|---|

| `MODEL\_PATH` | Model artifact path | `/app/models/model.joblib` |

| `MODEL\_VERSION` | Model version | `1.0.0` |

| `GIT\_SHA` | Source Git commit identifier | `unknown` |

| `DECISION\_THRESHOLD` | Classification threshold | `0.5` |

| `LOG\_LEVEL` | Application logging level | `INFO` |

| `REDIS\_HOST` | Redis service hostname | Not set |

| `REDIS\_PORT` | Redis service port | `6379` |

| `HOST\_PORT` | Host port mapped to API | `8000` |

| `IMAGE\_TAG` | Docker image tag | `1.0.0` |



\## 14. Data Versioning



DVC manages dataset versions independently of Git. Git tracks the small `.dvc` pointer files, while the dataset objects are stored in `dvc-remote/`.



To restore the dataset on a new machine, clone the repository and run:



```bash

dvc pull

```



\## 15. Maintainer



GitHub: https://github.com/sheharban333-bit



Docker Hub: https://hub.docker.com/r/sheharbano333/breast-cancer-triage-api

