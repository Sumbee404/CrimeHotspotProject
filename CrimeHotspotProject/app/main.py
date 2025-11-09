from datetime import datetime, timezone, timedelta
from typing import List, Optional, Dict, Any, cast
from fastapi import FastAPI, HTTPException, Query, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import os
import json
from uuid import uuid4

from .core.config import settings
from .core.analysis import calculate_hotspots, nearest_neighbor_route, calculate_distance
from .core.risk_analysis import risk_analyzer
from .core.logging_config import configure_logging
from .models.schemas import (
    CrimeIncident, 
    CrimeType, 
    Location, 
    HotspotZone, 
    PatrolPoint,
    PatrolRoute,
    GeoJSONRoute
)
from .models.orm import CrimeORM, RouteORM
from .db import SessionLocal, engine, Base
from sqlalchemy.orm import Session
from collections import Counter
from typing import cast as _cast

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    openapi_url=f"{settings.API_V1_STR}/openapi.json"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.BACKEND_CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# hotspot cache (derived, kept in-memory for now)
hotspot_cache: List[HotspotZone] = []

# Create required directories
os.makedirs(settings.ROUTES_DIR, exist_ok=True)
os.makedirs(settings.DATA_DIR, exist_ok=True)
os.makedirs(settings.MODEL_DIR, exist_ok=True)


@app.on_event("startup")
def on_startup():
    """Create DB tables on startup (development only)"""
    configure_logging()
    Base.metadata.create_all(bind=engine)


# Some runtimes (e.g. tests using TestClient) may not run the startup events.
# Create tables at import time as a safe fallback for test environments.
try:
    Base.metadata.create_all(bind=engine)
except Exception:
    # ignore DB creation errors at import time (e.g., permission issues)
    pass


@app.middleware("http")
async def log_requests(request: Request, call_next):
    import logging
    logger = logging.getLogger("app.requests")
    logger.info(f"Incoming request {request.method} {request.url}")
    response = await call_next(request)
    logger.info(f"Completed {request.method} {request.url} -> {response.status_code}")
    return response

def _to_aware_utc(dt: datetime) -> Optional[datetime]:
    """Convert datetime to UTC timezone-aware"""
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()





def orm_to_pydantic(r) -> CrimeIncident:
    """Convert a SQLAlchemy ORM CrimeORM instance into a CrimeIncident Pydantic model."""
    try:
        ct = CrimeType(r.crime_type)
    except Exception:
        ct = str(r.crime_type)

    lat = float(cast(Any, r.lat))
    lng = float(cast(Any, r.lng))
    timestamp = cast(Any, r.timestamp)
    description = str(r.description) if r.description is not None else None
    severity = int(cast(Any, r.severity)) if r.severity is not None else 1
    area_name = str(r.area_name) if r.area_name is not None else None

    return CrimeIncident(
        id=str(r.id),
        crime_type=ct,
        location=Location(lat=lat, lng=lng),
        timestamp=timestamp,
        description=description,
        severity=severity,
        area_name=area_name,
    )

# === ROUTE ENDPOINTS ===

@app.post("/api/routes")
async def save_route_geojson(route: GeoJSONRoute):
    """Save a patrol route as GeoJSON"""
    route_id = str(uuid4())
    filename = f"{route_id}.geojson"
    filepath = os.path.join(settings.ROUTES_DIR, filename)
    
    route.properties['route_id'] = route_id
    if 'created_at' not in route.properties:
        route.properties['created_at'] = datetime.now(timezone.utc).isoformat()
    
    with open(filepath, 'w') as f:
        json.dump(route.dict(), f, indent=2)
    return {"route_id": route_id, "message": "Route saved successfully"}

@app.get("/api/routes/{route_id}")
async def get_route(route_id: str):
    """Get a specific route by ID"""
    filepath = os.path.join(settings.ROUTES_DIR, f"{route_id}.geojson")
    if not os.path.exists(filepath):
        raise HTTPException(status_code=404, detail="Route not found")
    
    with open(filepath, 'r') as f:
        return json.load(f)

@app.get("/api/routes")
async def list_routes():
    """List all saved routes"""
    if not os.path.exists(settings.ROUTES_DIR):
        return []
        
    routes = []
    for filename in os.listdir(settings.ROUTES_DIR):
        if not filename.endswith('.geojson'):
            continue
        filepath = os.path.join(settings.ROUTES_DIR, filename)
        try:
            with open(filepath, 'r') as f:
                route = json.load(f)
                routes.append(route)
        except Exception as e:
            print(f"Error reading route {filename}: {e}")
    
    return routes

@app.delete("/api/routes/{route_id}")
async def delete_route(route_id: str):
    """Delete a route by ID"""
    filepath = os.path.join(settings.ROUTES_DIR, f"{route_id}.geojson")
    if not os.path.exists(filepath):
        raise HTTPException(status_code=404, detail="Route not found")
    
    try:
        os.remove(filepath)
        return {"message": "Route deleted successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error deleting route: {str(e)}")

# === CRIME INCIDENT ENDPOINTS (DB-backed) ===


@app.post("/api/crimes", response_model=CrimeIncident)
def add_crime_incident(crime: CrimeIncident, db: Session = Depends(get_db)):
    """Add a new crime incident to the database (stored via SQLAlchemy)"""
    # generate id if not provided
    cid = crime.id or f"CRIME_{uuid4().hex[:8]}"

    crime_orm = CrimeORM(
        id=cid,
        crime_type=crime.crime_type.value if isinstance(crime.crime_type, CrimeType) else str(crime.crime_type),
        lat=crime.location.lat,
        lng=crime.location.lng,
        timestamp=crime.timestamp,
        description=crime.description,
        severity=crime.severity,
        area_name=crime.area_name,
    )

    db.add(crime_orm)
    db.commit()
    db.refresh(crime_orm)
    hotspot_cache.clear()

    # Convert ORM values to plain Python types for the response
    stored_crime_type = crime_orm.crime_type
    try:
        stored_crime_type = CrimeType(stored_crime_type)
    except Exception:
        # leave as string if it doesn't map to the enum
        stored_crime_type = str(crime_orm.crime_type)

    lat = float(cast(Any, crime_orm.lat))
    lng = float(cast(Any, crime_orm.lng))
    timestamp = cast(Any, crime_orm.timestamp)
    description = str(crime_orm.description) if crime_orm.description is not None else None
    severity = int(cast(Any, crime_orm.severity)) if crime_orm.severity is not None else 1
    area_name = str(crime_orm.area_name) if crime_orm.area_name is not None else None

    return CrimeIncident(
        id=str(crime_orm.id),
        crime_type=stored_crime_type,
        location=Location(lat=lat, lng=lng),
        timestamp=timestamp,
        description=description,
        severity=severity,
        area_name=area_name,
    )


@app.get("/api/crimes", response_model=List[CrimeIncident])
def get_crimes(
    crime_type: Optional[CrimeType] = None,
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
    limit: int = Query(default=1000, le=10000),
    db: Session = Depends(get_db),
):
    """Retrieve crime incidents with filters from the DB"""
    query = db.query(CrimeORM)

    if crime_type:
        query = query.filter(CrimeORM.crime_type == crime_type.value)

    if start_date:
        sd = _to_aware_utc(start_date)
        if sd is not None:
            query = query.filter(CrimeORM.timestamp >= sd)

    if end_date:
        ed = _to_aware_utc(end_date)
        if ed is not None:
            query = query.filter(CrimeORM.timestamp <= ed)

    rows = query.order_by(CrimeORM.timestamp.desc()).limit(limit).all()

    result: List[CrimeIncident] = []
    for r in rows:
        # Defensive conversions from ORM to primitives
        try:
            ct = CrimeType(r.crime_type)
        except Exception:
            ct = str(r.crime_type)

        lat = float(cast(Any, r.lat))
        lng = float(cast(Any, r.lng))
        timestamp = cast(Any, r.timestamp)
        description = str(r.description) if r.description is not None else None
        severity = int(cast(Any, r.severity)) if r.severity is not None else 1
        area_name = str(r.area_name) if r.area_name is not None else None

        result.append(
            CrimeIncident(
                id=str(r.id),
                crime_type=ct,
                location=Location(lat=lat, lng=lng),
                timestamp=timestamp,
                description=description,
                severity=severity,
                area_name=area_name,
            )
        )

    return result


@app.delete("/api/crimes/{crime_id}")
def delete_crime(crime_id: str, db: Session = Depends(get_db)):
    """Delete a crime incident from DB"""
    row = db.query(CrimeORM).filter(CrimeORM.id == crime_id).first()
    if not row:
        raise HTTPException(status_code=404, detail="Crime not found")
    db.delete(row)
    db.commit()
    hotspot_cache.clear()
    return {"message": "Crime deleted successfully"}

# === HOTSPOT AND RISK ANALYSIS ENDPOINTS ===

@app.get("/api/hotspots", response_model=List[HotspotZone])
async def get_hotspots(
    recalculate: bool = False,
    eps_km: float = Query(default=settings.EPS_KM_CLUSTERING, ge=0.1, le=5.0),
    min_samples: int = Query(default=settings.MIN_SAMPLES_CLUSTERING, ge=2, le=20),
    days_back: int = Query(default=settings.DEFAULT_DAYS_BACK, ge=1, le=365)
):
    """Get crime hotspots"""
    if hotspot_cache and not recalculate:
        return hotspot_cache

    cutoff_date = datetime.now(timezone.utc) - timedelta(days=days_back)

    # query DB

    # query DB
    from sqlalchemy.orm import Session as _Session
    db = SessionLocal()
    try:
        rows = db.query(CrimeORM).filter(CrimeORM.timestamp >= cutoff_date).all()
        recent_crimes = [orm_to_pydantic(r) for r in rows]
    finally:
        db.close()

    hotspots = calculate_hotspots(recent_crimes, eps_km, min_samples)
    hotspot_cache.clear()
    hotspot_cache.extend(hotspots)

    return hotspots

@app.get("/api/risk-analysis")
def get_risk_analysis(area_name: str, time_window: Optional[int] = 24, db: Session = Depends(get_db)):
    """Get risk analysis for a specific area"""
    rows = db.query(CrimeORM).filter(CrimeORM.area_name == area_name).all()
    area_crimes = [orm_to_pydantic(r) for r in rows]
    return risk_analyzer.calculate_area_risk(area_crimes, area_name, time_window)

@app.get("/api/risk-predictions")
def get_risk_predictions(db: Session = Depends(get_db)):
    """Get risk predictions for all areas"""
    areas_rows = db.query(CrimeORM.area_name).filter(CrimeORM.area_name != None).distinct().all()
    areas = [a[0] for a in areas_rows if a[0]]
    predictions = []

    for area in areas:
        rows = db.query(CrimeORM).filter(CrimeORM.area_name == area).all()
        area_crimes = [orm_to_pydantic(r) for r in rows]
        risk_data = risk_analyzer.calculate_area_risk(area_crimes, area, time_window=24)
        predictions.append(risk_data)

    return {
        "total_areas": len(areas),
        "realtime_updated_areas": sum(1 for p in predictions if p['crime_trend'] != 'stable'),
        "risk_predictions": sorted(predictions, key=lambda x: x['risk_score'], reverse=True)
    }


# ------------------ MISC / FRONTEND CONTRACT ENDPOINTS ------------------
@app.get("/api/status")
def get_status(db: Session = Depends(get_db)):
    """Return a small status payload the frontend displays."""
    # count new crimes in last 24 hours
    cutoff = datetime.now(timezone.utc) - timedelta(hours=24)
    rows = db.query(CrimeORM).filter(CrimeORM.timestamp >= cutoff).all()
    new_count = len(rows)
    areas = len({_cast(Any, r.area_name) for r in rows if _cast(Any, r.area_name) is not None})
    return {
        'api': 'running',
        'realtime_status': {
            'new_crimes_reported': new_count,
            'areas_affected': areas,
            'last_update': datetime.now(timezone.utc).isoformat()
        }
    }


@app.get("/api/health")
def health_check(db: Session = Depends(get_db)):
    """Basic health endpoint for monitoring."""
    # quick DB ping
    try:
        # use SQLAlchemy text to be type-correct
        from sqlalchemy import text
        _ = db.execute(text("SELECT 1")).first()
        db_ok = True
    except Exception:
        db_ok = False

    return {"status": "ok", "db_ok": db_ok}


@app.get("/api/realtime-crimes")
def get_realtime_crimes(db: Session = Depends(get_db)):
    cutoff = datetime.now(timezone.utc) - timedelta(hours=24)
    rows = db.query(CrimeORM).filter(CrimeORM.timestamp >= cutoff).order_by(CrimeORM.timestamp.desc()).all()
    crimes = [orm_to_pydantic(r).dict() for r in rows]
    areas = len({r['area_name'] for r in crimes if r.get('area_name')})
    return {
        'total_new_crimes': len(crimes),
        'crimes': crimes,
        'areas_affected': areas,
        'last_update': datetime.now(timezone.utc).isoformat()
    }


@app.get("/api/crime-stats")
def get_crime_stats(db: Session = Depends(get_db)):
    """Return aggregated historical and realtime stats used by the frontend dashboards."""
    all_rows = db.query(CrimeORM).order_by(CrimeORM.timestamp.desc()).all()
    total_crimes = len(all_rows)
    areas = [_cast(Any, r.area_name) for r in all_rows if _cast(Any, r.area_name) is not None]
    total_areas = len(set(areas))

    # historical crime types
    hist_counter = Counter([r.crime_type for r in all_rows])
    historical = {
        'total_crimes': total_crimes,
        'total_areas': total_areas,
        'crime_types': dict(hist_counter),
        'top_crime_areas': {},
    }

    # top crime areas
    area_counter = Counter([r.area_name or 'Unknown' for r in all_rows])
    historical['top_crime_areas'] = dict(area_counter.most_common(10))

    # realtime window (24h)
    cutoff = datetime.now(timezone.utc) - timedelta(hours=24)
    recent = [r for r in all_rows if _cast(Any, r.timestamp) >= cutoff]
    recent_counter = Counter([_cast(Any, r.crime_type) for r in recent])
    recent_area_counter = Counter([_cast(Any, r.area_name) for r in recent if _cast(Any, r.area_name) is not None])

    realtime = {
        'new_crimes_count': len(recent),
        'total_new_crimes': len(recent),
        'areas_affected': len(recent_area_counter),
        'crime_types': dict(recent_counter),
    }

    # simple trend heuristic: compare last 24h vs average per day
    avg_per_day = total_crimes / max(1, (datetime.now(timezone.utc) - (all_rows[-1].timestamp if all_rows else datetime.now(timezone.utc))).days or 1)
    combined = {
        'trend': 'increasing' if len(recent) > avg_per_day else 'stable'
    }

    return {
        'historical': historical,
        'realtime': realtime,
        'combined': combined
    }


@app.post("/api/report-crime")
def report_crime(payload: Dict[str, Any], db: Session = Depends(get_db)):
    """Accept a frontend crime report payload, store it and return prediction + meta."""
    # create minimal CrimeORM entry
    cid = payload.get('id') or f"CRIME_{uuid4().hex[:8]}"
    crime_type = payload.get('crime_type') or payload.get('crimeType') or 'unknown'
    lat = float(payload.get('lat') or payload.get('location', {}).get('lat') or payload.get('coordinates', {}).get('lat', 0.0))
    lng = float(payload.get('lng') or payload.get('location', {}).get('lng') or payload.get('coordinates', {}).get('lon', 0.0))
    area_name = payload.get('area_name') or payload.get('area')
    desc = payload.get('description') or payload.get('notes')
    severity = int(payload.get('severity', 1))

    crime_orm = CrimeORM(
        id=cid,
        crime_type=str(crime_type),
        lat=lat,
        lng=lng,
        timestamp=datetime.now(timezone.utc),
        description=desc,
        severity=severity,
        area_name=area_name,
    )

    db.add(crime_orm)
    db.commit()
    db.refresh(crime_orm)
    hotspot_cache.clear()

    # compute area risk for the area
    rows = db.query(CrimeORM).filter(CrimeORM.area_name == area_name).all() if area_name else [crime_orm]
    area_crimes = [orm_to_pydantic(r) for r in rows]
    prediction = risk_analyzer.calculate_area_risk(area_crimes, area_name or 'Unknown', time_window=24)

    return {
        'crime_id': cid,
        'timestamp': crime_orm.timestamp.isoformat(),
        'prediction': prediction
    }


@app.get("/api/patrol-recommendations")
def get_patrol_recommendations(db: Session = Depends(get_db)):
    """Return a simple patrol recommendation payload for the frontend.
    Uses hotspot_cache or computes hotspots from recent crimes.
    """
    # ensure hotspots exist
    if not hotspot_cache:
        cutoff = datetime.now(timezone.utc) - timedelta(days=7)
        rows = db.query(CrimeORM).filter(CrimeORM.timestamp >= cutoff).all()
        recent = [orm_to_pydantic(r) for r in rows]
        hs = calculate_hotspots(recent, settings.EPS_KM_CLUSTERING, settings.MIN_SAMPLES_CLUSTERING)
        hotspot_cache.clear()
        hotspot_cache.extend(hs)

    priority_hotspots = []
    patrol_suggestions = []
    for idx, h in enumerate(hotspot_cache[:10], start=1):
        priority_hotspots.append({
            'center_lat': h.center.lat,
            'center_lon': h.center.lng,
            'crime_count': h.crime_count,
            'risk_score': h.risk_score,
        })

        suggestion = {
            'priority': idx,
            'type': 'hotspot',
            'area': f'hotspot_{idx}',
            'reason': f'{h.crime_count} recent incidents; risk {h.risk_score:.1f}',
            'coordinates': {'lat': h.center.lat, 'lon': h.center.lng},
            'recommended_time': 'IMMEDIATE' if h.risk_score >= 7.5 else 'SCHEDULE'
        }
        patrol_suggestions.append(suggestion)

    # current time period
    hour = datetime.now().hour
    if 6 <= hour < 12:
        period = 'morning'
    elif 12 <= hour < 17:
        period = 'afternoon'
    elif 17 <= hour < 21:
        period = 'evening'
    else:
        period = 'night'

    return {
        'current_time_period': period,
        'patrol_suggestions': patrol_suggestions,
        'priority_hotspots': priority_hotspots,
    }

# === PATROL OPTIMIZATION ENDPOINTS ===

@app.post("/api/optimize-patrol")
async def optimize_patrol_route(
    start_point: Location,
    patrol_points: List[PatrolPoint],
    optimization_type: str = "balanced"
):
    """Optimize patrol route"""
    waypoints = [p.location for p in patrol_points]
    route, total_distance = nearest_neighbor_route(start_point, waypoints)
    
    # Calculate estimated duration (assuming average speed of 30 km/h)
    duration = int((total_distance / 30) * 60)  # convert to minutes
    
    # Get nearby hotspots
    nearby_hotspots = [
        h for h in hotspot_cache
        if any(calculate_distance(loc, h.center) <= h.radius for loc in route)
    ]
    
    patrol_route = PatrolRoute(
        route_id=str(uuid4()),
        waypoints=route,
        total_distance=total_distance,
        estimated_duration=duration,
        priority_zones=[f"hotspot_{i}" for i, _ in enumerate(nearby_hotspots)],
        route_type=optimization_type
    )
    
    return patrol_route