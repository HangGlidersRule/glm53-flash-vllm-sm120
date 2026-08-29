# GLM-5.3 official LMCache port

Build on an amd64 host with the exact local base and donor image IDs expected
by `build.sh`:

```bash
./build.sh
```

Native four-rank hybrid engine-driven verification image:
`sha256:5ad5ee36653fa4e8bd075f0cf523b1024bb42979f1abe38c4e6d09b1bf2721e9`.

The image inherits immutable derivative
`sha256:1e131a3c0f3347ca24286cd24a3a14f8117faed63bebec3c3fe50af682841c91`.
Its proven vLLM/KDA Mamba allocation remains unchanged: the model sees only the
real recurrent-state bytes with the padded physical page stride. LMCache's
connector-owned cache dictionary receives a zero-copy `[NB, 1, BS, CS]` view
that exposes each complete padded page. B12X layout and native vLLM extensions
remain inherited unchanged.

LMCache 0.5.4 imports `PrometheusMetricReader`, so the lane also ships
`opentelemetry-exporter-prometheus`. The official donor image carries 0.61b0,
which declares `opentelemetry-sdk~=1.40.0` and therefore conflicts with this
lane's protected OTel API/SDK 1.44.0; downgrading the SDK is not allowed. The
lane instead copies the already-qualified 0.65b0 build (`opentelemetry-sdk~=1.44.0`)
from `glm53-flash-b12x-owned:65ee126-cutlass462-fp8-ignore-lmcache48`, which was
installed there from the hash-pinned PyPI wheel recorded in `source-manifest.json`.

LMCache 0.5.4 declares `opentelemetry-exporter-prometheus<=0.61b0`, so 0.65b0 sits
above its ceiling. The protected base already sits above LMCache's other OTel
ceilings (`opentelemetry-api` 1.44.0, `prometheus_client` 0.26.0), so the choice is
which pin to exceed, not whether to exceed one. The image verifier therefore calls
`lmcache.v1.mp_observability.otel_init.init_otel_metrics`, the exact Prometheus
pull fallback that raised `ModuleNotFoundError` in the sidecar, so the deviation is
proven at build time instead of assumed.

LMCache's `GPUCacheContext.__init__` imports `cupy` to wrap its own CUDA stream
in `cupy.cuda.ExternalStream`, so server registration died on
`ModuleNotFoundError: No module named 'cupy'`. The lane copies the official
donor's `cupy-cuda13x` 14.0.1 build (`cupy`, `cupy_backends`, `cupyx` and its
dist-info) straight out of the pinned donor image with a build stage. CuPy is
the only package added: its declared requirements, `numpy<2.6,>=2.0` and
`cuda-pathfinder==1.*,>=1.3.3`, are already satisfied by the protected base
(numpy 2.1.0, cuda-pathfinder 1.6.0), so nothing is downgraded. The 193 MB tree
is not committed to `payload/`; the image verifier instead re-checks all 2428
recorded files against the wheel's own RECORD and then runs the exact
`ExternalStream` / `launch_host_func` sequence from the crashing call site on
the GPU.

`payload/bin/` restores the three console scripts that `lmcache-0.5.4.dist-info/RECORD`
declares but the payload copy omitted, so `lmcache`, `lmcache_server`, and
`lmcache_controller` run directly. Their shebangs point at `/opt/glm53-venv/bin/python`
rather than the donor's `/usr/bin/python3`, matching how pip writes console
scripts into this venv.
