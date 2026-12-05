# SkinSense web client (PWA): Vite build served by Caddy, which also terminates HTTPS and proxies the APIs.
# The Caddyfile is mounted from deploy/Caddyfile by deploy/docker-compose.yml.
# Needs the extra build context "inference" (../inference), which docker-compose.yml passes; on its own:
#   docker build --build-context inference=../inference client/

# The phone's copy of the symptom-text encoder (same files as the inference image, plus the text model as head.json),
# downloaded from Google's official ONNX export at a pinned revision and trimmed, so ~250 MB never goes into Git.
FROM python:3.11-slim AS symptom-text
ARG EG2_REVISION=daa72c51243991dfcaf9f9137d2c573d8f7790c0
RUN pip install --no-cache-dir onnx numpy huggingface_hub
WORKDIR /build
COPY --from=inference build_text_encoder.py ./
COPY --from=inference models/text/eg2_en_ur_kept_ids.npy models/text/symptom_head_v1.json ./models/text/
RUN python build_text_encoder.py --revision ${EG2_REVISION} --out /build/symptom-text-v1     --head models/text/symptom_head_v1.json

# Just those files, for hosts that serve /models from a folder (deploy/AZURE.md, local `npm run dev`):
#   docker build --target symptom-text-files --build-context inference=../inference #     -o public/models/symptom-text-v1 .
FROM scratch AS symptom-text-files
COPY --from=symptom-text /build/symptom-text-v1 /

FROM node:22-alpine AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
RUN npm run build

FROM caddy:2-alpine
COPY --from=build /app/dist /srv
COPY --from=symptom-text /build/symptom-text-v1 /srv/models/symptom-text-v1
EXPOSE 80 443 443/udp
