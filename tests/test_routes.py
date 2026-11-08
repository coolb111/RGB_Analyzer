"""Public entry points and intentional removal of the previous API."""
import unittest

from fastapi.testclient import TestClient

from backend.app import app


class RouteTests(unittest.TestCase):
    def test_health_and_frontend(self):
        with TestClient(app) as client:
            self.assertEqual(client.get('/api/health').json(), {'status': 'ok'})
            self.assertEqual(client.get('/').status_code, 200)

    def test_legacy_routes_and_interface_are_absent(self):
        with TestClient(app) as client:
            for path in ('/api/analyze', '/api/analyze-zip', '/api/compare-models'):
                with self.subTest(path=path):
                    self.assertEqual(client.post(path).status_code, 404)
            self.assertEqual(client.get('/__debug/static').status_code, 404)
            self.assertEqual(client.get('/static/experiments/index.html').status_code, 404)


if __name__ == '__main__': unittest.main()
