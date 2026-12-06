# Triton 26.07 plus the three packages the Python preprocessing models need.
ARG TRITON_BASE=nvcr.io/nvidia/tritonserver:26.07-py3
FROM ${TRITON_BASE}
RUN pip install --no-cache-dir --break-system-packages \
      tokenizers==0.23.3 pillow==13.0.0 opencv-python-headless==5.1.0.95 \
 && python3 -c "import tokenizers, PIL, cv2, numpy; print('preprocessing deps ok', cv2.__version__, numpy.__version__)"
