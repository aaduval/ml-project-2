# Environment of every Kuma job: uv, data, uv cache and Python stay in our private scratch folder.
# uv is only installed on the login nodes: its binary is copied to bin/ (single static file).
export PATH=/scratch/bolze/ml-acras/bin:$PATH
export ACRAS_V2_DATA_DIR=/scratch/bolze/ml-acras/data
export UV_CACHE_DIR=/scratch/bolze/ml-acras/uv-cache
export UV_PYTHON_INSTALL_DIR=/scratch/bolze/ml-acras/uv-python
export UV_PROJECT_ENVIRONMENT=/scratch/bolze/ml-acras/venv
