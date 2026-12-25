FROM python:3.11-slim

WORKDIR /workspace

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY TASK.md /workspace/TASK.md
COPY data/sweep_manifest.json /workspace/data/sweep_manifest.json
COPY data/sweeps /workspace/data/sweeps

RUN mkdir -p /workspace/output

CMD ["/bin/bash"]
