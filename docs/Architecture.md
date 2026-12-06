# Backend Architecture

## Layered Design

The Flask backend (`backend/app/`) follows strict separation of concerns:

1. **Routes (`app/routes/`)**: HTTP method/URL mapping, rate-limit decorators, and JWT/RBAC guards only. Never access MongoDB or ML internals directly.
2. **Controllers (`app/controllers/`)**: Extract query/JSON inputs, invoke services, and format HTTP status codes and JSON/CSV/PDF responses.
3. **Services (`app/services/`)**: Business rules, registration/login ordering, RBAC/last-admin guards, prediction orchestration, `range_observations`, alert generation, dashboard aggregations, and report generation.
4. **Repositories (`app/models/`)**: One module per MongoDB collection (`user.py`, `machine.py`, `prediction.py`, `alert.py`, `settings.py`, `refresh_token.py`), index creation (`ensure_all_indexes`), and UTC/ObjectId JSON serialization (`app/utils/helpers.py`).
5. **ML (`app/ml/`) & Validation (`app/utils/validators.py`)**:
   - `model_loader.py` loads `MaintenanceModel` and `trained_models/feature_ranges.json` once at startup.
   - `prediction.py` runs `ColumnTransformer` preprocessing + `XGBClassifier.predict_proba` + XGBoost log-odds `pred_contribs=True` using thresholds from `trained_models/model_config.json`.

## MongoDB Collections & Indexes

- `users`: unique `username`, unique `email`, `status`
- `machines`: unique `machine_id`
- `predictions`: `(created_at DESC, machine_id ASC)`, `(machine_id ASC, created_at DESC)`
- `alerts`: `created_at DESC`, `(acknowledged, resolved)`, `machine_id`
- `settings`: unique `user_id`
- `refresh_tokens`: TTL index on `expires_at` (`expireAfterSeconds=0`), unique `token_hash`, `user_id`

If MongoDB Atlas is unreachable at startup, `init_mongo()` logs a warning and the API still boots; `/api/health` reports `status: "degraded"` while DB-backed routes return `503 Database unavailable`.

## Running & Testing

```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m flask --app run create-user --role admin
.\.venv\Scripts\python.exe run.py
```
