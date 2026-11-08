"""FastAPI entry point for the RGB Analyzer frontend and current API."""
import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
FRONTEND_DIR = PROJECT_DIR / 'frontend'

# Also support starting uvicorn from inside the backend directory.
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))
from backend.service import router as automatic_router

app = FastAPI(title='RGB Personality Analyzer')
app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)
if FRONTEND_DIR.exists():
    app.mount('/static', StaticFiles(directory=str(FRONTEND_DIR)), name='static')


@app.middleware('http')
async def disable_cache(request, call_next):
    response = await call_next(request)
    path = request.url.path
    if path == '/' or path.startswith('/static/') or path.endswith(('.html', '.css', '.js')):
        response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
        response.headers['Pragma'] = 'no-cache'
        response.headers['Expires'] = '0'
    return response


@app.get('/', include_in_schema=False)
def root():
    index_path = FRONTEND_DIR / 'index.html'
    if index_path.exists():
        return FileResponse(
            index_path,
            media_type='text/html',
            headers={
                'Cache-Control': 'no-store, no-cache, must-revalidate, max-age=0',
                'Pragma': 'no-cache',
                'Expires': '0',
            },
        )
    return {'message': 'RGB Personality Analyzer API is running', 'health': '/api/health',
            'frontend_dir': str(FRONTEND_DIR)}


@app.get('/favicon.ico', include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get('/api/health')
def health_check():
    return {'status': 'ok'}


app.include_router(automatic_router)
