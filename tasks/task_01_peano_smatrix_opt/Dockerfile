FROM python:3.11-slim

WORKDIR /workspace

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY TASK.md /workspace/TASK.md
COPY data/network_config.json /workspace/data/network_config.json

RUN mkdir -p /workspace/output

CMD ["/bin/bash"]
