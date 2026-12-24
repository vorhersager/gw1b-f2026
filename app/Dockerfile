# The GW model visualizer as one image: the built React page, the API server and the engine that runs the model.
# Hugging Face builds this file when the folder app/ is uploaded to a Docker Space. On a laptop with Docker:
#     docker build -t gw-space app          (from the repository's top folder)
#     docker run --rm -p 7860:7860 -e HF_TOKEN gw-space

# stage 1: build the page
FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
# writes /web/dist
RUN npm run build

# stage 2: the server, with the built page next to it
FROM python:3.12-slim
# Hugging Face runs the container as user 1000; the model's files are downloaded into this user's home
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1
WORKDIR $HOME/app
COPY --chown=user server/requirements.txt server/requirements.txt
# the CPU build of PyTorch first: the build on PyPI brings 3 GB of GPU libraries that a CPU Space never uses
RUN pip install --no-cache-dir torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r server/requirements.txt
COPY --chown=user server/ server/
COPY --chown=user registry.yaml .
COPY --chown=user --from=web /web/dist web/dist
EXPOSE 7860
CMD ["uvicorn", "server.main:app", "--host", "0.0.0.0", "--port", "7860"]
