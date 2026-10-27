#!/usr/bin/env bash
# API 서버 실행. API 키는 환경변수 API_KEY 또는 api_key.txt(git에 안 올라감)에서 읽는다.
cd "$(dirname "$0")"
# 분할(BiRefNet)·2DGS(gsplat)용 torch/CUDA 환경 (dense_method=fused에 필요).
export PG_GPU_PYTHON="${PG_GPU_PYTHON:-/home/hpl/miniconda3/envs/mesh/bin/python}"
exec /home/hpl/miniconda3/envs/foot_modeling/bin/python -m uvicorn api.main:app --host 0.0.0.0 --port 5052
