import requests

url = "https://openaipublic.blob.core.windows.net/gpt-2/models/124M/hparams.json"

r = requests.get(url)

print(r.status_code)

with open("hparams.json", "wb") as f:
    f.write(r.content)

print("saved")