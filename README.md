SPS GenAI — Assignment 4 API Deployment
1. Dependencies Installation

The project does not require a virtual environment.
All runtime dependencies are installed from requirements.txt.

Install dependencies locally:

pip install -r requirements.txt


PyTorch / TorchVision are CPU-only wheels installed inside the Docker image.
No CUDA or GPU setup is required.

2. No .venv in repository

A local .venv is not uploaded and not required.
The project is designed to run in a clean environment (Docker or local).

3. Running the API
Option A — Docker (recommended)

Build:

docker build -t sps-a4 .


Run:

docker run -p 8000:8000 sps-a4


API Documentation:

http://localhost:8000/docs