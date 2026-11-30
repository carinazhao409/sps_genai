from io import BytesIO
from PIL import Image
from fastapi.testclient import TestClient
from fridge_app.api import app


def test_recognition_contract():
    image = BytesIO()
    Image.new('RGB', (64, 64), 'red').save(image, format='PNG')
    with TestClient(app) as client:
        classes = client.get('/ingredients').json()['classes']
        response = client.post('/recognize', files={
            'file': ('test.png', image.getvalue(), 'image/png')
        })
        assert response.status_code == 200
        result = response.json()
        assert result['prediction'] in classes
        assert result['requires_confirmation'] is True
        assert len(result['alternatives']) == 3
        assert result['prediction'] == result['alternatives'][0]['ingredient']
        assert all(0 <= x['confidence'] <= 1 for x in result['alternatives'])
        assert result['low_confidence'] == (result['confidence'] < .70)
