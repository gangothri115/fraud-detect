#!/bin/bash

echo "Starting FastAPI on HuggingFace public port..."

uvicorn api:app --host 0.0.0.0 --port 7860
