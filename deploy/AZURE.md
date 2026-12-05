# Deploying SkinSense: backend on Azure, web app on Vercel

```
phone / PC browser ──► Vercel (the PWA: HTML, JS, service worker)        free
        │
        └────────────► Azure VM  https://<name>.<region>.cloudapp.azure.com
                         Caddy (HTTPS) ─► API (Node) ─► Postgres
                                       └► inference (ONNX: photo + Whisper)
                                       └► /models/* (on-device model files, ~350 MB)
```

Why a VM and not Vercel for everything: the inference service (ONNX Runtime + a text encoder, ~1 GB of memory) and
Postgres cannot run on Vercel. Why a VM's free Azure DNS name: you have no domain, and phones need real HTTPS for the
microphone and offline mode. Caddy gets a Let's Encrypt certificate for the `cloudapp.azure.com` name for free.

The 350 MB of on-device models are served from the VM, not Vercel, to stay inside Vercel's free-tier limits. Each phone
downloads them once. Azure includes 100 GB of outbound data a month, roughly 250 phone installs.

## Cost on the $100 student credit (estimates, check the Azure pricing calculator)

| Item | Per month |
|---|---|
| VM `Standard_B2s` (2 vCPU, 4 GB), Ubuntu 24.04 | ~$30–35 |
| 32 GB Standard SSD disk | ~$2.5 |
| Static public IP (Standard) | ~$3.7 |
| Vercel Hobby | $0 |

About $37–42 a month if it runs 24/7, so the credit lasts ~2.5 months. **Deallocate the VM when you are not
demoing** (`az vm deallocate`): compute billing stops and only the disk and IP (~$6) continue, which stretches the
credit to most of a year. The credit expires 03/12/2027 either way.

## 1. Open Azure Cloud Shell (nothing to install)

portal.azure.com, then the `>_` icon in the top bar, then **Bash**. Everything below runs there. Student accounts can
restrict regions and VM sizes. If a command says the region or size is not allowed, change `LOCATION` or `SIZE` to one
it lists (`az vm list-skus -l <region> --size Standard_B2 -o table`).

## 2. Create the VM

```bash
RG=skinsense-rg
LOCATION=indiasouthcentral       # Hyderabad. Azure for Students only allows eastasia, malaysiawest, polandcentral,
                                 # koreacentral and indiasouthcentral; Standard_B2s was only unrestricted in indiasouthcentral
VM=skinsense-vm
DNS=skinsense-$RANDOM            # becomes <DNS>.<LOCATION>.cloudapp.azure.com, must be unique
SIZE=Standard_B2s

az group create -n $RG -l $LOCATION
az vm create -g $RG -n $VM --image Ubuntu2404 --size $SIZE \
  --admin-username azureuser --ssh-key-values ~/.ssh/skinsense_azure.pub \   # make it first: ssh-keygen -t ed25519 -f ~/.ssh/skinsense_azure -N ''
  --os-disk-size-gb 32 --storage-sku StandardSSD_LRS \
  --public-ip-sku Standard --public-ip-address-dns-name $DNS
az vm open-port -g $RG -n $VM --port 80  --priority 1010
az vm open-port -g $RG -n $VM --port 443 --priority 1020
echo "$DNS.$LOCATION.cloudapp.azure.com"     # <- this is your DOMAIN

# Azure's network drops full-size packets from containers (pip/npm hang during the build). Do this on the VM in step 3.
```

Port 22 (SSH) is open from anywhere by default. Restrict it to your IP:
portal, then the VM, then **Networking**, then the SSH rule, then Source = *My IP address*.

Stop surprise bills: `az vm auto-shutdown -g $RG -n $VM --time 1800` (shuts down daily at 18:00 UTC), and in the
portal open **Cost Management, Budgets** and add a $30 alert on the subscription.

## 3. Install Docker and swap on the VM

```bash
az ssh vm -g $RG -n $VM --local-user azureuser     # or: ssh azureuser@<the VM's public IP>
sudo apt update && sudo apt install -y git git-lfs
curl -fsSL https://get.docker.com | sudo sh && sudo usermod -aG docker azureuser   # log out and back in after
sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
```

Also lower Docker's MTU, or image builds hang on `pip install`:

```bash
echo '{"mtu": 1350}' | sudo tee /etc/docker/daemon.json && sudo systemctl restart docker
```

## 4. Deploy the backend

```bash
git clone https://github.com/m-ayan-asif/AI-Optimization-for-Low-Resource-Devices.git skinsense
cd skinsense && git lfs install && git lfs pull
cd deploy && cp azure.env.example .env && chmod 600 .env
nano .env     # DOMAIN=<from step 2>, ACME_EMAIL, CORS_ORIGIN (fill after step 5), and the secrets:
              #   POSTGRES_PASSWORD=$(openssl rand -hex 24)   JWT_SECRET=$(openssl rand -hex 32)
# the phone's symptom-text model (~250 MB, trimmed from Google's ONNX export; not in Git), served by the edge from
# client/public/models like the other on-device models
docker build --target symptom-text-files --build-context inference=../inference   -o ../client/public/models/symptom-text-v1 ../client
docker compose -f docker-compose.azure.yml up -d --build
docker compose -f docker-compose.azure.yml ps        # wait for inference to show (healthy), a few minutes
curl https://<DOMAIN>/api/health                      # should answer once the certificate is issued
```

On a fresh server all migrations (001 to 006) run automatically on first boot of the empty database.

## 5. Deploy the web app on Vercel

1. vercel.com, **Add New, Project**, import the GitHub repo.
2. **Root Directory: `client`**. Vercel then reads `client/vercel.json` (build command, COOP/COEP headers, SPA fallback; it
   removes the model files from the build because the VM serves them).
3. **Environment Variables** (Production and Preview):
   - `VITE_API_URL` = `https://<DOMAIN>`
   - `VITE_MODEL_BASE` = `https://<DOMAIN>`
4. Deploy. Copy the URL Vercel gives you (e.g. `https://skinsense-xyz.vercel.app`).
5. Back on the VM, set `CORS_ORIGIN=https://skinsense-xyz.vercel.app` in `deploy/.env` and apply it:
   `docker compose -f docker-compose.azure.yml up -d`.

## 6. Check it works

- Open the Vercel URL on a phone, register, run a screening with symptom text, and look at the result and heatmap.
- Install it to the home screen, then run one screening offline after the models have downloaded (needs Wi-Fi once).
- Chrome DevTools, Application tab: check there is no CORS error and that `crossOriginIsolated` is `true` in the
  console (needed for fast multi-threaded Whisper).

## Updating

**Automatic.** Every push to `main` is deployed to the VM a few minutes after its CI passes. The Vercel app redeploys
by itself as well. A timer on the VM (`deploy/autodeploy.sh`) checks `main` every 5 minutes and at boot, so a push made
while the VM is deallocated is deployed when it starts. For each new commit it:

1. backs up the database to `~/backups` (the last 10 are kept);
2. pulls the code and the LFS files;
3. applies the migrations in `server/migrations` that it has not applied before, in name order;
4. builds the phone's symptom-text model if it is missing;
5. rebuilds and restarts the containers, then waits until they are healthy.

It never deploys a commit whose CI failed. If a deploy fails, the error is in the log and the next commit is tried. If
the build is what failed, the old containers keep running.

```bash
sudo bash deploy/autodeploy.sh install   # once per VM (done on the current one)
sudo bash deploy/autodeploy.sh status    # deployed commit and the end of the log
sudo bash deploy/autodeploy.sh run       # check now instead of waiting for the timer
less /var/log/skinsense-autodeploy.log
```

Because migrations run automatically, a migration must never be edited after it is merged. Add a new numbered file
instead. Each must also work with the API that is still running until the new one starts, so add columns and tables
rather than renaming or dropping in the same release.

**By hand** (e.g. on a VM without the timer):

```bash
cd skinsense && git pull && git lfs pull && cd deploy
docker compose -f docker-compose.azure.yml exec -T db psql -U skinsense -d skinsense < ../server/migrations/<new migration>.sql
docker compose -f docker-compose.azure.yml up -d --build
```

Retraining batches (`documentation/RETRAINING.md`) are written to the `retraining` volume. To see what is waiting:
`docker compose -f docker-compose.azure.yml exec api node scripts/retraining.js status`.

## Backups (it holds patient data)

```bash
docker compose -f docker-compose.azure.yml exec -T db pg_dump -U skinsense skinsense | gzip > ~/backup-$(date +%F).sql.gz
```

Run it by cron (`crontab -e`, `0 2 * * *`) and copy the file off the VM (Azure Blob Storage: 5 GB free on the student
offer). Also enable disk snapshots in the portal if the credit allows.
