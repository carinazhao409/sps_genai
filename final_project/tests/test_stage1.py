from fridge_app.ingredients import parse_list, minutes, normalize
from fridge_app.recommend import recommend

def test_parse():
    assert parse_list('c("a, b", NA, "salt")')==['a, b',None,'salt']
    assert minutes('PT24H45M')==1485
    assert minutes('bad') is None
    assert normalize(' Eggs ')=='egg'

def test_rank():
    rows=[dict(id=1,ingredients=['egg','salt'],minutes=10),dict(id=2,ingredients=['egg','milk','salt'],minutes=20),dict(id=3,ingredients=['egg'],minutes=90)]
    result=recommend(rows,['eggs','salt'],30)
    assert [r['id'] for r in result]==[1,2]
    assert result[0]['coverage']==1
    assert result[1]['missing']==['milk']
