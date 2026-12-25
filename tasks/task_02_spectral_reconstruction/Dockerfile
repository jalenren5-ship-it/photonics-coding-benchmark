FROM python:3.11-slim

WORKDIR /workspace

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY TASK.md /workspace/TASK.md
COPY data/transmission_matrix.npz /workspace/data/transmission_matrix.npz
COPY data/measurements.json /workspace/data/measurements.json

RUN mkdir -p /workspace/output

CMD ["/bin/bash"]
