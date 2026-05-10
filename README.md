# dp-accountant

Differential-privacy RDP accountant + per-user epsilon budget service for the
AgeDefy platform.

## What it does
- **RDP accountant** for the sub-sampled Gaussian mechanism (Wang et al. 2019).
- **Pure-DP accounting** for the sub-sampled Laplace mechanism with basic
  composition + privacy-amplification.
- **Per-user epsilon ledger** in SQLite (`/data/dp-ledger.sqlite3`).
- Atomic `spend` endpoint that **fails closed** with HTTP 409 when a request
  would push the user over their yearly budget (`DP_USER_YEARLY_BUDGET`,
  default `10.0`).

## API
- `GET  /healthz`
- `POST /v1/budget/check` — `{user_id, epsilon_request, delta}` → would-be allow/deny
- `POST /v1/budget/spend` — `{user_id, mechanism: {kind, sensitivity, noise_multiplier, sample_rate, steps}, delta, purpose}` → atomic spend + receipt
- `GET  /v1/budget/{user_id}` — current snapshot
- `GET  /v1/ledger/{user_id}` — recent spend events
- `GET  /v1/config`

## Run locally
```bash
poetry install
poetry run uvicorn app.main:app --port 8080
```

## Container
```bash
docker run -p 8080:8080 -v dp-data:/data \
  -e DP_USER_YEARLY_BUDGET=10.0 \
  ghcr.io/kryst-investments-llc/dp-accountant:0.1.0
```

## License
Apache-2.0
