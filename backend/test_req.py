import urllib.request, json
req = urllib.request.Request('http://127.0.0.1:8000/predict', data=json.dumps({'age': 50, 'gender': 'Male', 'height': 170.0, 'weight': 70.0, 'ap_hi': 120.0, 'ap_lo': 80.0, 'cholesterol': 'Normal', 'gluc': 'Normal', 'smoke': 'No', 'alco': 'No', 'active': 'Yes'}).encode('utf-8'), headers={'Content-Type': 'application/json'})
try:
  urllib.request.urlopen(req)
except Exception as e:
  print(e.read().decode('utf-8'))
