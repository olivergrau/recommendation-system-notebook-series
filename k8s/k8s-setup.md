# Recommendation Pipeline on Kubernetes — Cheat-Sheet

## 0) Prerequisites (once)

* Docker Desktop → WSL2 engine enabled → Kubernetes enabled
* WSL Ubuntu has GPU working:

  ```bash
  nvidia-smi
  docker run --rm --gpus all nvidia/cuda:12.4.0-base-ubuntu22.04 nvidia-smi
  ```
* `kubectl` installed and context set:

  ```bash
  kubectl config use-context docker-desktop
  kubectl get nodes
  ```

## 1) Build local images (compose or direct)

Add explicit `image:` tags in `docker-compose.yml`:

```yaml
services:
  retrieval:
    build: { context: ., dockerfile: docker/Dockerfile.retrieval }
    image: recsys/retrieval:dev
  reranking:
    build: { context: ., dockerfile: docker/Dockerfile.reranking }
    image: recsys/reranking:dev
  recommending:
    build: { context: ., dockerfile: docker/Dockerfile.recommending }
    image: recsys/recommending:dev
```

Build:

```bash
docker compose build
# or individually:
docker build -t recsys/retrieval:dev   -f docker/Dockerfile.retrieval   .
docker build -t recsys/reranking:dev   -f docker/Dockerfile.reranking   .
docker build -t recsys/recommending:dev -f docker/Dockerfile.recommending .
```

Tip: build inside WSL and keep code/images on the Linux filesystem for speed.

## 2) Kubernetes manifests (namespace, config, secrets)

Create `k8s/`:

**k8s/namespace.yaml**

```yaml
apiVersion: v1
kind: Namespace
metadata:
  name: recsys-dev
```

**k8s/config.yaml**

```yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: recsys-config
  namespace: recsys-dev
data:
  LOG_LEVEL: "info"
  TOPK_RETRIEVAL: "200"
  RERANK_K: "50"
```

**k8s/secret.yaml**

```yaml
apiVersion: v1
kind: Secret
metadata:
  name: recsys-secrets
  namespace: recsys-dev
type: Opaque
stringData:
  API_KEY: "change-me"
```

## 3) Deployments + Services

### A) retrieval

**k8s/retrieval-deploy.yaml**

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: retrieval
  namespace: recsys-dev
spec:
  replicas: 1
  selector: { matchLabels: { app: retrieval } }
  template:
    metadata: { labels: { app: retrieval } }
    spec:
      containers:
      - name: retrieval
        image: recsys/retrieval:dev
        imagePullPolicy: IfNotPresent
        ports: [{ containerPort: 8000 }]
        envFrom:
        - configMapRef: { name: recsys-config }
        - secretRef:    { name: recsys-secrets }
        readinessProbe:
          httpGet: { path: /health, port: 8000 }
          initialDelaySeconds: 3
          periodSeconds: 5
          failureThreshold: 12
        startupProbe:
          httpGet: { path: /health, port: 8000 }
          periodSeconds: 2
          failureThreshold: 60
        livenessProbe:
          httpGet: { path: /health, port: 8000 }
          initialDelaySeconds: 10
          periodSeconds: 10
---
apiVersion: v1
kind: Service
metadata:
  name: retrieval
  namespace: recsys-dev
spec:
  selector: { app: retrieval }
  ports:
  - port: 8000
    targetPort: 8000
```

### B) reranking (waits for retrieval)

**k8s/reranking-deploy.yaml**

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: reranking
  namespace: recsys-dev
spec:
  replicas: 1
  selector: { matchLabels: { app: reranking } }
  template:
    metadata: { labels: { app: reranking } }
    spec:
      initContainers:
      - name: wait-for-retrieval
        image: curlimages/curl:8.10.1
        command:
        - sh
        - -c
        - |
          echo "waiting for retrieval..."
          until curl -sf http://retrieval:8000/health; do sleep 2; done
          echo "retrieval is up"
      containers:
      - name: reranking
        image: recsys/reranking:dev
        imagePullPolicy: IfNotPresent
        ports: [{ containerPort: 8000 }]
        envFrom:
        - configMapRef: { name: recsys-config }
        - secretRef:    { name: recsys-secrets }
        readinessProbe:
          httpGet: { path: /health, port: 8000 }
          initialDelaySeconds: 5
          periodSeconds: 5
          failureThreshold: 12
        startupProbe:
          httpGet: { path: /health, port: 8000 }
          periodSeconds: 2
          failureThreshold: 60
        livenessProbe:
          httpGet: { path: /health, port: 8000 }
          initialDelaySeconds: 20
          periodSeconds: 10
---
apiVersion: v1
kind: Service
metadata:
  name: reranking
  namespace: recsys-dev
spec:
  selector: { app: reranking }
  ports:
  - port: 8000
    targetPort: 8000
```

### C) recommending (waits for reranking)

**k8s/recommending-deploy.yaml**

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: recommending
  namespace: recsys-dev
spec:
  replicas: 1
  selector: { matchLabels: { app: recommending } }
  template:
    metadata: { labels: { app: recommending } }
    spec:
      initContainers:
      - name: wait-for-reranking
        image: curlimages/curl:8.10.1
        command:
        - sh
        - -c
        - |
          echo "waiting for reranking..."
          until curl -sf http://reranking:8000/health; do sleep 2; done
          echo "reranking is up"
      containers:
      - name: recommending
        image: recsys/recommending:dev
        imagePullPolicy: IfNotPresent
        ports: [{ containerPort: 8000 }]
        envFrom:
        - configMapRef: { name: recsys-config }
        - secretRef:    { name: recsys-secrets }
        readinessProbe:
          httpGet: { path: /health, port: 8000 }
          initialDelaySeconds: 3
          periodSeconds: 5
          failureThreshold: 12
        startupProbe:
          httpGet: { path: /health, port: 8000 }
          periodSeconds: 2
          failureThreshold: 60
        livenessProbe:
          httpGet: { path: /health, port: 8000 }
          initialDelaySeconds: 10
          periodSeconds: 10
---
apiVersion: v1
kind: Service
metadata:
  name: recommending
  namespace: recsys-dev
spec:
  selector: { app: recommending }
  ports:
  - port: 8000
    targetPort: 8000
```

Apply all:

```bash
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/config.yaml -f k8s/secret.yaml
kubectl apply -f k8s/retrieval-deploy.yaml -f k8s/reranking-deploy.yaml -f k8s/recommending-deploy.yaml
kubectl -n recsys-dev get pods,svc
```

## 4) Local access during development

Port-forward quickly:

```bash
kubectl -n recsys-dev port-forward svc/retrieval   9001:8000
kubectl -n recsys-dev port-forward svc/reranking   9002:8000
kubectl -n recsys-dev port-forward svc/recommending 9003:8000
```

Call via `http://localhost:9001`, `:9002`, `:9003`.

## 5) Optional GPU enablement (toggle)

Install NVIDIA device plugin DaemonSet:

```bash
kubectl apply -f https://raw.githubusercontent.com/NVIDIA/k8s-device-plugin/v0.17.3/deployments/static/nvidia-device-plugin.yml
kubectl -n kube-system get ds | grep nvidia
kubectl describe node docker-desktop | grep -A2 -i 'nvidia.com/gpu'
```

Add GPU to the service that needs it (e.g., reranking):

```yaml
# inside the container spec of the GPU-using deployment
resources:
  limits:
    nvidia.com/gpu: 1
```

Remove those 3 lines to disable GPU again.

## 6) Dev loop

```bash
# Rebuild changed service
docker compose build reranking

# Roll it out
kubectl -n recsys-dev rollout restart deploy/reranking
kubectl -n recsys-dev rollout status  deploy/reranking

# Inspect
kubectl -n recsys-dev logs deploy/reranking -f
kubectl -n recsys-dev get pods -o wide
kubectl -n recsys-dev describe pod <pod-name>
```

## 7) Troubleshooting quick refs

* Image pull errors:

  ```bash
  kubectl -n recsys-dev describe pod <pod> | sed -n '/Events:/,$p'
  docker images | grep -E 'recsys|reranking|recommending'
  ```

  Fix by retagging or rebuilding with the expected names; ensure `imagePullPolicy: IfNotPresent`.
* Pending GPU pods:

  * Device plugin running?
  * Node shows `nvidia.com/gpu` in Allocatable?
  * Temporarily remove GPU limits to continue testing.
* Health/sequence issues:

  * Ensure `/health` endpoint returns 200 only when ready.
  * Check `initContainers` logs to see if dependency wait loops are succeeding.
* Reset your stack:

  ```bash
  kubectl delete namespace recsys-dev
  # then re-apply manifests
  ```

## 8) Optional: simple ingress (one URL)

Later, install an ingress controller (e.g., nginx) and create an Ingress that routes `/retrieval`, `/reranking`, `/recommending` to the three Services. For local dev, port-forwarding is usually faster.
