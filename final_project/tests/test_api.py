from fastapi.testclient import TestClient
from fridge_app.api import app

def test_application():
    with TestClient(app) as client:
        assert client.get('/health').json()['recipes']==23554
        assert len(client.get('/ingredients').json()['classes'])==12
        assert client.get('/').status_code==200
        payload={'inventory':['egg','tomato','onion'],'max_minutes':60}
        r=client.post('/recommend',json=payload)
        assert r.status_code==200
        assert r.json()['eligible_catalog']==3903
        assert all(x['data_quality']['status']=='count_consistent' for x in r.json()['recipes'])
        assert client.post('/suggest',json=payload).status_code==200
        assert client.post('/recommend',json={'inventory':[]}).status_code==422
        assert client.post('/recognize',files={'file':('bad.jpg',b'bad','image/jpeg')}).status_code==422
        assert client.get('/recipe/-1').status_code==404
        assert client.post('/recommend',json={**payload,'mode':'explore'}).status_code==200
