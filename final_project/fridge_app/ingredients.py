import re
import json

ALIASES = {'granulated sugar':'sugar','white sugar':'sugar','eggs':'egg','tomatoes':'tomato','onions':'onion','potatoes':'potato','carrots':'carrot','bananas':'banana','apples':'apple','lemons':'lemon','garlic cloves':'garlic','garlic clove':'garlic','fresh spinach':'spinach'}

def normalize(value):
    value = re.sub(r'\s+', ' ', str(value).strip().lower())
    return ALIASES.get(value, value)

def parse_list(value):
    if not isinstance(value, str): return []
    value = value.strip()
    if not value: return []
    if value.startswith('c(') and value.endswith(')'):
        value = '[' + value[2:-1] + ']'
    # R uses NA for missing elements; replace only outside quoted strings.
    value = re.sub(r'"(?:\\.|[^"\\])*"|\bNA(?:_character_)?\b', lambda m: m.group() if m.group().startswith('"') else 'null', value)
    try:
        result = json.loads(value)
        if isinstance(result, str): return [result]
        return result if isinstance(result, list) else []
    except (ValueError, TypeError):
        return []

def minutes(value):
    m = re.fullmatch(r'P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?)?', str(value))
    if not m or not any(m.groups()): return None
    d,h,mi,s = (int(x or 0) for x in m.groups())
    return d*1440+h*60+mi+(s+59)//60
