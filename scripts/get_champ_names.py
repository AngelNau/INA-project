import json
import urllib.request

url = "https://ddragon.leagueoflegends.com/cdn/16.9.1/data/en_US/champion.json"

with urllib.request.urlopen(url) as response:
    data = json.load(response)

champion_names = [champ['name'] for champ in data['data'].values()]

with open("champ_names.txt", "w", encoding="utf-8") as f:
    for name in champion_names:
        f.write(name + "\n")

print(f"Saved {len(champion_names)} champion names to champ_names.txt")