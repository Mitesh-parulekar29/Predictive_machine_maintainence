# Predictive Maintenance API Documentation

Base URL: `http://127.0.0.1:5001`  
Allowed CORS Origin: `http://localhost:5173` (with `supports_credentials=True` for the `httpOnly` refresh cookie).

---

## Authentication & Security Overview

- **Access Token**: Short-lived JWT (15 minutes), sent in `Authorization: Bearer <access_token>`.
- **Refresh Token**: Long-lived JWT (7 days), stored in an `httpOnly` cookie (`refresh_token_cookie`, path `/api/auth`) and hashed (SHA-256) in MongoDB `refresh_tokens`.
- **Public Endpoints**: Only `GET /api/health`, `POST /api/auth/register`, and `POST /api/auth/login` are public. All other endpoints require a valid JWT for an `active` user.
- **Role-Based Access Control**: User management endpoints (`GET /api/users`, `/approve`, `/disable`, `/enable`, `/role`) require `role: "admin"` (`403` for `operator`).
- **Bootstrap First Admin (CLI only)**:
  ```powershell
  flask --app run create-user --role admin
  ```

---

## Model Transparency & Screening Disclaimer

- **Model**: `XGBClassifier` (`xgboost_model.pkl`) + `ColumnTransformer` (`preprocessor.pkl`) trained on `factory_sensor_simulator_2040.csv` (target: `Failure_Within_7_Days`).
- **Thresholds** (from `backend/trained_models/model_config.json`):
  - `HIGH` (`Critical`): probability >= `0.85`
  - `MEDIUM` (`At Risk`): probability >= `0.67`
  - `LOW` (`Healthy`): probability < `0.67`
- **Test Set Performance** (`model_config.json`):
  - ROC-AUC: `0.983` | PR-AUC: `0.753`
  - HIGH band: recall `0.864` (86.4%), precision `0.599` (59.9%)
  - MEDIUM band: recall `0.949` (94.9%), precision `0.500` (50.0%)
- **Screening Tool Notice**: Predictions are statistical screening signals only. They never claim time-to-failure, early-warning lead time, or identify a specific damaged component.
- **Units**: Temperatures are accepted, stored, and returned in Celsius (`Temperature_C`).

---

## Endpoints

### 1. Health & Root

#### `GET /api/health` (Public)
Reports API, MongoDB connection, and ML model status. Returns `200` when the model is loaded (`status: "ok"` if DB connected, `"degraded"` if DB unavailable) or `503` if the model failed to load.

**Response (`200`)**
```json
{
  "status": "ok",
  "api": "running",
  "database": {
    "connected": true,
    "status": "connected",
    "database": "predictx",
    "error": null
  },
  "model": {
    "loaded": true,
    "dataset": "factory_sensor_simulator_2040.csv",
    "target": "Failure_Within_7_Days",
    "feature_count": 51,
    "feature_ranges_loaded": true,
    "thresholds": {
      "high": 0.85,
      "medium": 0.67
    },
    "error": null
  }
}
```

#### `GET /` (Protected)
Returns basic running confirmation.

**Response (`200`)**
```json
{
  "message": "Predictive Maintenance ML API is running"
}
```

---

### 2. Authentication

#### `POST /api/auth/register` (Public, Rate limit: 5/hour per IP)
Creates a new `operator` account in `pending` status. Does not log the user in.

**Request JSON**
```json
{
  "full_name": "Jane Operator",
  "username": "jane_op",
  "email": "jane@factory.com",
  "password": "Password1",
  "confirm_password": "Password1"
}
```

**Response (`201`)**
```json
{
  "message": "Registration submitted. An administrator must approve your account before login.",
  "user": {
    "id": "6753...",
    "username": "jane_op",
    "email": "jane@factory.com",
    "full_name": "Jane Operator",
    "role": "operator",
    "status": "pending",
    "created_at": "2026-12-06T10:30:00+00:00",
    "approved_at": null,
    "approved_by": null
  }
}
```

**Validation Errors (`400`) / Duplicate (`409`)**
```json
{
  "error": "Registration failed",
  "errors": {
    "username": "Username already taken"
  }
}
```

#### `POST /api/auth/login` (Public, Rate limit: 10/minute per IP)
Verifies `username` and `password` first (`401` on mismatch without revealing status), then checks account status (`403` if `pending` or `disabled`). Sets `refresh_token_cookie` (`httpOnly`).

**Request JSON**
```json
{
  "username": "jane_op",
  "password": "Password1"
}
```

**Response (`200`)**
```json
{
  "access_token": "<jwt>",
  "token_type": "Bearer",
  "user": {
    "id": "6753...",
    "username": "jane_op",
    "email": "jane@factory.com",
    "full_name": "Jane Operator",
    "role": "operator",
    "status": "active"
  }
}
```

#### `POST /api/auth/refresh` (Refresh Cookie Required)
Reads `refresh_token_cookie`, verifies it is active and unrevoked in MongoDB, and returns a fresh access token.

**Response (`200`)**
```json
{
  "access_token": "<new_jwt>",
  "token_type": "Bearer"
}
```

#### `POST /api/auth/logout` (Refresh Cookie or Bearer Token Required)
Revokes the refresh token in MongoDB and clears JWT cookies.

**Response (`200`)**
```json
{
  "message": "Logged out successfully"
}
```

---

### 3. Users & Profile

#### `GET /api/users/me` (Protected)
Returns the authenticated user's profile (including `role` for UI display).

**Response (`200`)**
```json
{
  "user": {
    "id": "6753...",
    "username": "jane_op",
    "email": "jane@factory.com",
    "full_name": "Jane Operator",
    "role": "operator",
    "status": "active"
  }
}
```

#### `PUT /api/users/me` (Protected)
Updates `full_name` and/or `email` (`role` and `status` cannot be changed here; attempting to change them returns `403`).

**Request JSON**
```json
{
  "full_name": "Jane M. Operator",
  "email": "jane.m@factory.com"
}
```

**Response (`200`)**
```json
{
  "message": "Profile updated",
  "user": {
    "id": "6753...",
    "username": "jane_op",
    "email": "jane.m@factory.com",
    "full_name": "Jane M. Operator",
    "role": "operator",
    "status": "active"
  }
}
```

#### `GET /api/users?status=pending` (Admin)
Lists users, optionally filtered by `status` (`pending` | `active` | `disabled`).

**Response (`200`)**
```json
{
  "users": [ ... ]
}
```

#### `POST /api/users/{id}/approve` (Admin)
Approves a `pending` account (`status` becomes `active`).

#### `POST /api/users/{id}/disable` (Admin)
Disables a user account and revokes all its refresh tokens. Admins cannot disable themselves or the last active admin (`400`).

#### `POST /api/users/{id}/enable` (Admin)
Re-enables a `disabled` account.

#### `PUT /api/users/{id}/role` (Admin)
Changes a user's role (`"admin"` or `"operator"`). Admins cannot demote themselves or the last active admin (`400`).

**Request JSON**
```json
{
  "role": "admin"
}
```

---

### 4. Prediction

#### `POST /predict` (Protected)
Validates sensor readings, runs XGBoost screening inference, flags inputs outside `trained_models/feature_ranges.json` in `range_observations`, stores the prediction in MongoDB, and creates an alert if risk is `HIGH` (`critical`) or `MEDIUM` (`warning`).

**Required Input Fields**:
- `Machine_Type` (one of the 33 equipment types in `validators.py`, e.g., `"Mixer"`, `"3D_Printer"`, `"Forklift_Electric"`, `"CNC_Lathe"`, etc.)
- `AI_Supervision` (`true` / `false`)
- `Installation_Year`, `Operational_Hours`, `Temperature_C`, `Vibration_mms`, `Sound_dB`, `Oil_Level_pct`, `Coolant_Level_pct`, `Power_Consumption_kW`, `Last_Maintenance_Days_Ago`, `Maintenance_History_Count`, `Failure_History_Count`, `Error_Codes_Last_30_Days`, `AI_Override_Events`

**Optional Fields**:
- `machine_id` (user-entered asset ID, e.g. `"M-104"`; defaults to `"UNASSIGNED"` if omitted)
- `Laser_Intensity`, `Hydraulic_Pressure_bar`, `Coolant_Flow_L_min`, `Heat_Index` (numeric or `null`)

**Request JSON**
```json
{
  "machine_id": "M-104",
  "Machine_Type": "Mixer",
  "Installation_Year": 2015,
  "Operational_Hours": 60000,
  "Temperature_C": 125.0,
  "Vibration_mms": 12.0,
  "Sound_dB": 80.0,
  "Oil_Level_pct": 60.0,
  "Coolant_Level_pct": 55.0,
  "Power_Consumption_kW": 150.0,
  "Last_Maintenance_Days_Ago": 100,
  "Maintenance_History_Count": 4,
  "Failure_History_Count": 2,
  "AI_Supervision": true,
  "Error_Codes_Last_30_Days": 3,
  "AI_Override_Events": 1
}
```

**Response (`200`)**
```json
{
  "success": true,
  "prediction_id": "6753...",
  "machine_id": "M-104",
  "failure_probability": 0.05,
  "maintenance_risk": "LOW",
  "status": "Healthy",
  "recommendation": "Continue normal monitoring; low screening risk detected.",
  "top_factors": [
    { "feature": "Temperature_C", "impact": 0.042 }
  ],
  "range_observations": [
    {
      "feature": "Temperature_C",
      "value": 125.0,
      "training_min": -15.73,
      "training_max": 123.53,
      "direction": "above",
      "message": "Temperature_C (125.0) is above the training data range (-15.73 to 123.53)"
    }
  ],
  "screening_tool": true,
  "disclaimer": "This model is a statistical screening tool only. Failure probability reflects similarity to historical patterns and does not predict time-to-failure, early-warning lead time, or identify a specific damaged component.",
  "alert_id": null,
  "created_at": "2026-12-06T10:35:00+00:00"
}
```

---

### 5. Dashboard

#### `GET /api/dashboard` (Protected)
Returns latest health counts per distinct machine, critical screening flags (`predicted_failures`), alert count, and 10 most recent prediction activities.

**Response (`200`)**
```json
{
  "health_counts": {
    "healthy": 4,
    "at_risk": 1,
    "critical": 1
  },
  "predicted_failures": 1,
  "total_registered_machines": 6,
  "monitored_machines": 6,
  "total_predictions": 24,
  "open_alerts": 2,
  "recent_activity": [
    {
      "id": "6753...",
      "machine_id": "M-104",
      "machine_type": "Mixer",
      "failure_probability": 0.02,
      "maintenance_risk": "LOW",
      "status": "Healthy",
      "created_at": "2026-12-06T10:35:00+00:00"
    }
  ]
}
```

---

### 6. History

#### `GET /api/history` (Protected)
Query parameters:
- `machine_id` (string)
- `risk` (`HIGH` | `MEDIUM` | `LOW`)
- `result` or `status` (`Healthy` | `At Risk` | `Critical`)
- `start_date`, `end_date` (ISO-8601 date or datetime)
- `sort_by` (`created_at` | `failure_probability` | `machine_id` | `maintenance_risk`, default `created_at`)
- `sort_order` (`asc` | `desc`, default `desc`)
- `page` (default `1`), `limit` (default `20`, max `100`)
- `format` (`json` default | `csv`)

**Response (`200`, JSON)**
```json
{
  "predictions": [ ... ],
  "total": 12,
  "page": 1,
  "limit": 20
}
```

When `format=csv`, returns `text/csv` attachment (`prediction_history.csv`).

#### `GET /api/history/{id}` (Protected)
Returns the full stored prediction document (`404` if not found).

---

### 7. Alerts

#### `GET /api/alerts` (Protected)
Query parameters: `acknowledged` (`true`/`false`), `resolved` (`true`/`false`), `machine_id`, `page`, `limit`.

**Response (`200`)**
```json
{
  "alerts": [
    {
      "id": "6753...",
      "machine_id": "M-303",
      "prediction_id": "6753...",
      "severity": "critical",
      "title": "Critical: HIGH screening risk on M-303",
      "description": "Screening failure probability 94.94% (HIGH risk). Inspect machine immediately; elevated screening risk detected.",
      "acknowledged": false,
      "resolved": false,
      "created_at": "2026-12-06T10:35:00+00:00"
    }
  ],
  "total": 1,
  "page": 1,
  "limit": 50
}
```

#### `PUT /api/alerts/{id}` (Protected)
Updates `acknowledged` and/or `resolved` flags.

**Request JSON**
```json
{
  "acknowledged": true,
  "resolved": false
}
```

---

### 8. Machines

#### `GET /api/machines` (Protected)
Optional query param: `?machine_type=Mixer`.

#### `POST /api/machines` (Protected)
**Request JSON**
```json
{
  "machine_id": "M-104",
  "name": "Line 1 Mixer",
  "machine_type": "Mixer"
}
```

**Response (`201`)**
```json
{
  "machine": {
    "id": "6753...",
    "machine_id": "M-104",
    "name": "Line 1 Mixer",
    "machine_type": "Mixer",
    "created_at": "2026-12-06T10:30:00+00:00",
    "updated_at": "2026-12-06T10:30:00+00:00"
  }
}
```

#### `GET /api/machines/{id}` (Protected)
Looks up by MongoDB ObjectId or user-entered `machine_id`.

#### `PUT /api/machines/{id}` (Protected)
Updates `machine_id`, `name`, or `machine_type`.

#### `DELETE /api/machines/{id}` (Protected)
Deletes machine (`200` on success, `404` if not found).

---

### 9. Reports

#### `GET /api/reports/summary` (Protected)
Returns 30-day screening totals, machine health statistics (share of each machine's latest prediction that is `Healthy`), 5-week volume, breakdown by `Machine_Type`, and 30-day sensor averages.

**Response (`200`)**
```json
{
  "period_days": 30,
  "generated_at": "2026-12-06T10:40:00+00:00",
  "total_predictions": 3,
  "failure_predictions": 1,
  "risk_breakdown": { "high": 1, "medium": 1, "low": 1 },
  "machine_health_statistics": {
    "total_machines": 3,
    "healthy": 1,
    "at_risk": 1,
    "critical": 1,
    "healthy_share_pct": 33.33
  },
  "weekly_volume": [ ... ],
  "results_by_category": [ ... ],
  "sensor_averages": {
    "temperature_c": 66.37,
    "operational_hours": 79897.0,
    "vibration_mms": 16.48
  },
  "disclaimer": "This model is a statistical screening tool only..."
}
```

#### `GET /api/reports/export?format=csv|pdf` (Protected)
Streams `maintenance_report.csv` (`text/csv`) or `maintenance_report.pdf` (`application/pdf`).

---

### 10. Settings

#### `GET /api/settings` (Protected)
Returns per-user preferences (or defaults if none saved yet).

#### `PUT /api/settings` (Protected)
**Request JSON**
```json
{
  "temperature_unit": "C",
  "dashboard_refresh": 60,
  "notifications": {
    "critical_alerts": true,
    "warning_alerts": true,
    "email_digest": false
  }
}
```

---

### 11. Standard Error Payloads

All errors return JSON:
- `400`: `{"error": "...", "details": ...}` or `{"error": "Validation failed", "errors": {...}}`
- `401`: `{"error": "Authentication required" | "Invalid token" | "Token has expired" | "Invalid username or password"}`
- `403`: `{"error": "Admin privileges required" | "Account is pending admin approval" | "Account has been disabled"}`
- `404`: `{"error": "Endpoint not found" | "<Resource> not found"}`
- `405`: `{"error": "Method not allowed"}`
- `409`: `{"error": "...", "errors": {...}}`
- `429`: `{"error": "Too many requests", "details": "..."}`
- `503`: `{"error": "Database unavailable", "details": "..."}`
