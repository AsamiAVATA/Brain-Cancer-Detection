import requests
from pathlib import Path

url = 'http://127.0.0.1:8080/api/predict'
file_path = Path('dataset/yes/Y1.jpg')

with open(file_path, 'rb') as f:
    files = {'file': ('Y1.jpg', f, 'image/jpeg')}
    data = {'model': 'Random Forest'}
    resp = requests.post(url, files=files, data=data)
    print('status', resp.status_code)
    print(resp.text)
