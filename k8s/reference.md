# The Setup

**Kustomize** lets you layer Kubernetes manifests without copy-pasting.
You now have three layers:

* **base/** – reusable, environment-agnostic building blocks.

  * Deployments + Services for `retrieval`, `reranking`, `recommending`
  * Shared `ConfigMap` + `Secret`
  * Health probes and initContainers that encode the startup order (A → B → C)

* **dev/** – an overlay for your local dev environment.

  * Sets the **namespace** `recsys-dev`
  * Optionally pins/rewrites image tags to `:dev`
  * Reuses everything from **base/**

* **dev-gpu/** (you called it “gpu-dev” — name doesn’t matter, I used `dev-gpu`)

  * Stacks **on top of dev/**
  * Adds a **patch** that requests a GPU for `reranking`
  * Optionally installs the **NVIDIA device plugin** DaemonSet

So you can apply either:

* `kubectl apply -k k8s/dev`  → normal dev, **no GPU**
* `kubectl apply -k k8s/dev-gpu` → dev **with GPU** (if available)

# Final directory structure

```text
k8s/
├─ base/
│  ├─ kustomization.yaml
│  ├─ config.yaml
│  ├─ secret.yaml
│  ├─ retrieval-deploy.yaml
│  ├─ reranking-deploy.yaml
│  └─ recommending-deploy.yaml
│
├─ dev/
│  ├─ kustomization.yaml
│  └─ namespace.yaml
│
└─ dev-gpu/
   ├─ kustomization.yaml
   └─ patch-reranking-gpu.yaml
```

# What each file does (at a glance)

**base/kustomization.yaml**
Lists the reusable resources (config, secret, three deployments + services).

**base/\*-deploy.yaml**
One Deployment + one Service per component.

* Health endpoint: `/health` on port `8000`
* Readiness / liveness / startup probes configured
* `reranking` and `recommending` use **initContainers** to wait for their upstreams:

  * `reranking` waits for `retrieval:8000/health`
  * `recommending` waits for `reranking:8000/health`

**base/config.yaml** / **base/secret.yaml**
Shared non-secret/secret values, mounted via `envFrom`.

**dev/kustomization.yaml**

* Sets `namespace: recsys-dev`
* Rewrites image tags to `:dev` (so your local images are used)
* Pulls in **../base** and **namespace.yaml**

**dev/namespace.yaml**
Creates the `recsys-dev` namespace.

**dev-gpu/kustomization.yaml**

* Includes **../dev**
* (Optionally) applies NVIDIA device plugin manifest
* Merges **patch-reranking-gpu.yaml** to request 1 GPU

**dev-gpu/patch-reranking-gpu.yaml**
Adds:

```yaml
resources:
  limits:
    nvidia.com/gpu: "1"
```

to the `reranking` container.

# Daily workflow

Build images (compose or direct):

```bash
docker compose build
# or:
docker build -t recsys/retrieval:dev    -f docker/Dockerfile.retrieval    .
docker build -t recsys/reranking:dev    -f docker/Dockerfile.reranking    .
docker build -t recsys/recommending:dev -f docker/Dockerfile.recommending .
```

Deploy without GPU:

```bash
kubectl apply -k k8s/dev
kubectl -n recsys-dev get pods,svc
```

Deploy with GPU:

```bash
kubectl apply -k k8s/dev-gpu
kubectl -n recsys-dev get pods
```

Port-forward for quick local calls:

```bash
kubectl -n recsys-dev port-forward svc/retrieval     9001:8000
kubectl -n recsys-dev port-forward svc/reranking     9002:8000
kubectl -n recsys-dev port-forward svc/recommending  9003:8000
```

Iterate on one service:

```bash
docker compose build reranking
kubectl -n recsys-dev rollout restart deploy/reranking
kubectl -n recsys-dev logs deploy/reranking -f
```

Reset the stack:

```bash
kubectl delete -k k8s/dev         # or k8s/dev-gpu
kubectl apply  -k k8s/dev
```

# Common tweaks you might add

* **Replicas** in an overlay (e.g., scale `retrieval` to 2 in dev):

  ```yaml
  patchesStrategicMerge:
    - patch-retrieval-replicas.yaml
  ```

  ```yaml
  # patch-retrieval-replicas.yaml
  apiVersion: apps/v1
  kind: Deployment
  metadata: { name: retrieval }
  spec:
    replicas: 2
  ```

* **Ingress** overlay for a single local URL that routes to all three services.

* **Resource requests/limits** overlays for perf/stability testing.

* **Config differences** per environment (e.g., `config-dev.yaml` vs. `config-staging.yaml`).
