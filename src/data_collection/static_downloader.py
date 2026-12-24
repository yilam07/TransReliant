from __future__ import annotations
import csv, hashlib, io, logging, os, zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import sys
import requests

# Make project-root modules importable when this script is run directly.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from database import TransitDatabase, utc_now
from config.settings import DB_PATH, STATIC_ARCHIVE_DIR, LOG_DIR

BASE_DIR = PROJECT_ROOT
BASE_URL = os.getenv('GTFS_STATIC_URL', 'https://api.data.gov.my/gtfs-static/prasarana')
CATEGORY = os.getenv('GTFS_STATIC_CATEGORY', 'rapid-bus-mrtfeeder')
SOURCE_URL = f'{BASE_URL}?category={CATEGORY}'
TARGET = 'T410'
TIMEOUT = max(10, int(os.getenv('STATIC_TIMEOUT', '60')))
ARCHIVE_DIR = STATIC_ARCHIVE_DIR
ARCHIVE_DIR.mkdir(parents=True, exist_ok=True); LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s',
    handlers=[logging.StreamHandler(), logging.FileHandler(LOG_DIR/'static_downloader.log', encoding='utf-8')])
log = logging.getLogger('t410_static_downloader')
db = TransitDatabase(DB_PATH)

def read_table(zf: zipfile.ZipFile, filename: str) -> list[dict[str, str]]:
    match = next((n for n in zf.namelist() if Path(n).name.lower() == filename.lower()), None)
    if match is None: return []
    with zf.open(match) as raw:
        return list(csv.DictReader(io.TextIOWrapper(raw, encoding='utf-8-sig', newline='')))

def num(value):
    if value in (None, ''): return None
    try: return int(float(value))
    except (ValueError, TypeError): return None

def real(value):
    if value in (None, ''): return None
    try: return float(value)
    except (ValueError, TypeError): return None

def download() -> bytes:
    r = requests.get(SOURCE_URL, timeout=TIMEOUT, headers={'User-Agent':'T410-Adaptive-Transit-Connector/1.2'})
    r.raise_for_status(); content = r.content
    if not content: raise ValueError('Static GTFS endpoint returned an empty response')
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            bad = zf.testzip()
            if bad: raise ValueError(f'GTFS ZIP CRC error: {bad}')
            names = {Path(n).name.lower() for n in zf.namelist()}
            missing = {'routes.txt','stops.txt','trips.txt','stop_times.txt'} - names
            if missing: raise ValueError(f'Missing required GTFS files: {sorted(missing)}')
    except zipfile.BadZipFile as e: raise ValueError('Endpoint did not return a valid ZIP file') from e
    return content

def archive(content: bytes) -> Path:
    # UTC date folders and unique timestamped filenames; never overwrite snapshots.
    now = datetime.now(timezone.utc); folder = ARCHIVE_DIR / now.strftime('%Y-%m-%d'); folder.mkdir(parents=True, exist_ok=True)
    stem = f'gtfs_static_{now.strftime("%Y%m%dT%H%M%SZ")}'
    path = folder / f'{stem}.zip'; i = 1
    while path.exists(): path = folder / f'{stem}_{i}.zip'; i += 1
    path.write_bytes(content); return path

def extract_t410(content: bytes) -> dict[str, Any]:
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        routes_all=read_table(zf,'routes.txt'); stops_all=read_table(zf,'stops.txt')
        trips_all=read_table(zf,'trips.txt'); times_all=read_table(zf,'stop_times.txt')
        shapes_all=read_table(zf,'shapes.txt')
    # Mirrors the previous preparation logic: locate T410 using its published
    # route name, then use the internal GTFS route_id for trip relationships.
    routes=[r for r in routes_all if (r.get('route_short_name','').strip().upper()==TARGET or r.get('route_long_name','').strip().upper()==TARGET)]
    if not routes:
        names=sorted({(r.get('route_short_name') or r.get('route_long_name') or '').strip() for r in routes_all})
        raise ValueError(f'Could not find T410 in routes.txt route_short_name/route_long_name. Names sample: {names[:30]}')
    route_ids={r.get('route_id') for r in routes if r.get('route_id')}
    trips=[t for t in trips_all if t.get('route_id') in route_ids]
    trip_ids={t.get('trip_id') for t in trips if t.get('trip_id')}
    times=[x for x in times_all if x.get('trip_id') in trip_ids]
    stop_ids={x.get('stop_id') for x in times if x.get('stop_id')}
    stops=[s for s in stops_all if s.get('stop_id') in stop_ids]
    shape_ids={t.get('shape_id') for t in trips if t.get('shape_id')}
    shapes=[s for s in shapes_all if s.get('shape_id') in shape_ids]
    return {'routes':routes,'trips':trips,'times':times,'stops':stops,'shapes':shapes,'route_ids':sorted(route_ids)}

def import_snapshot(content: bytes, checksum: str, archive_path: Path):
    data=extract_t410(content)
    prior=db.fetch_all('SELECT version_id FROM static_feed_versions WHERE feed_name=? AND checksum=? ORDER BY version_id DESC LIMIT 1',(CATEGORY,checksum))
    if prior:
        log.info('Checksum already imported as version_id=%s; archive retained, DB import skipped',prior[0]['version_id'])
        return int(prior[0]['version_id']),False,{}
    route_id=','.join(data['route_ids']) or TARGET
    counts={k:len(data[v]) for k,v in [('routes','routes'),('stops','stops'),('trips','trips'),('stop_times','times'),('shapes','shapes')]}
    # Insert metadata and all related GTFS rows atomically.
    with db.connection() as conn:
        cur=conn.execute('''INSERT INTO static_feed_versions
            (feed_name,route_id,downloaded_at_utc,source_url,checksum,notes)
            VALUES (?,?,?,?,?,?)''',(CATEGORY,route_id,utc_now(),SOURCE_URL,checksum,
            f'Target route name={TARGET}; archived_file={archive_path}'))
        vid=int(cur.lastrowid)
        conn.executemany('''INSERT INTO static_routes
            (feed_version_id,route_id,agency_id,route_short_name,route_long_name,route_type)
            VALUES (?,?,?,?,?,?)''',[(vid,r.get('route_id'),r.get('agency_id'),r.get('route_short_name'),r.get('route_long_name'),num(r.get('route_type'))) for r in data['routes']])
        conn.executemany('''INSERT INTO static_stops
            (feed_version_id,stop_id,stop_code,stop_name,latitude,longitude) VALUES (?,?,?,?,?,?)''',
            [(vid,s.get('stop_id'),s.get('stop_code'),s.get('stop_name'),real(s.get('stop_lat')),real(s.get('stop_lon'))) for s in data['stops']])
        conn.executemany('''INSERT INTO static_trips
            (feed_version_id,trip_id,route_id,service_id,shape_id,direction_id,trip_headsign) VALUES (?,?,?,?,?,?,?)''',
            [(vid,t.get('trip_id'),t.get('route_id'),t.get('service_id'),t.get('shape_id'),num(t.get('direction_id')),t.get('trip_headsign')) for t in data['trips']])
        conn.executemany('''INSERT INTO static_stop_times
            (feed_version_id,trip_id,stop_sequence,stop_id,arrival_time,departure_time) VALUES (?,?,?,?,?,?)''',
            [(vid,t.get('trip_id'),num(t.get('stop_sequence')),t.get('stop_id'),t.get('arrival_time'),t.get('departure_time')) for t in data['times']])
        conn.executemany('''INSERT INTO static_shapes
            (feed_version_id,shape_id,shape_pt_sequence,shape_pt_lat,shape_pt_lon,shape_dist_traveled) VALUES (?,?,?,?,?,?)''',
            [(vid,s.get('shape_id'),num(s.get('shape_pt_sequence')),real(s.get('shape_pt_lat')),real(s.get('shape_pt_lon')),real(s.get('shape_dist_traveled'))) for s in data['shapes']])
    log.info('Imported version_id=%s counts=%s',vid,counts)
    return vid,True,counts

def run_once():
    log.info('Downloading static GTFS from %s',SOURCE_URL)
    content=download(); checksum=hashlib.sha256(content).hexdigest(); path=archive(content)
    vid,imported,counts=import_snapshot(content,checksum,path)
    result={'version_id':vid,'imported':imported,'sha256':checksum,'archive_path':str(path),'row_counts':counts}
    db.log_event('INFO','static_downloader','STATIC_FEED_IMPORTED' if imported else 'STATIC_FEED_UNCHANGED',
        'Static GTFS downloaded and archived; database import completed or skipped by checksum.',result)
    return result

if __name__=='__main__':
    try: log.info('Completed: %s',run_once())
    except Exception as exc:
        log.exception('Static GTFS operation failed')
        try: db.log_event('ERROR','static_downloader','STATIC_FEED_FAILED',str(exc),{'source_url':SOURCE_URL})
        except Exception: log.exception('Could not record failure event')
        raise
