import os
import sys
import csv
import json
import time
import requests

API_KEY = "RGAPI-45e7c724-8883-4c02-88c7-c35ed896a69a"

if not API_KEY:
    raise ValueError("Set RIOT_API_KEY environment variable.")

HEADERS = {"X-Riot-Token": API_KEY}
MATCHES_PER_PLAYER = 20
QUEUE_ID = 420  # Ranked Solo/Duo only

# ── Item name cache (auto-loads per patch) ────────────────────
item_name_cache = {}

def get_item_names_for_patch(patch):
    if patch not in item_name_cache:
        url = f"https://ddragon.leagueoflegends.com/cdn/{patch}.1/data/en_US/item.json"
        r = requests.get(url, timeout=10)
        if r.status_code == 200:
            item_name_cache[patch] = {
                int(k): v["name"] for k, v in r.json()["data"].items()
            }
            print(f"  [DataDragon] Loaded item names for patch {patch}")
        else:
            print(f"  [DataDragon] Failed to load items for patch {patch}, using IDs")
            item_name_cache[patch] = {}
    return item_name_cache[patch]

# ── Rune ID → name mapping (most common keystones) ────────────
RUNE_NAMES = {
    8005: "Press the Attack",
    8008: "Lethal Tempo",
    8010: "Conqueror",
    8021: "Fleet Footwork",
    8112: "Electrocute",
    8124: "Predator",
    8128: "Dark Harvest",
    9923: "Hail of Blades",
    8214: "Summon Aery",
    8229: "Arcane Comet",
    8230: "Phase Rush",
    8351: "Glacial Augment",
    8358: "Unsealed Spellbook",
    8360: "First Strike",
    8369: "First Strike",
    8439: "Aftershock",
    8465: "Guardian",
    8437: "Grasp of the Undying",
    8242: "Lethal Tempo",
}

# ── Summoner spell ID → name ───────────────────────────────────
SUMMONER_SPELLS = {
    1:  "Cleanse",
    3:  "Exhaust",
    4:  "Flash",
    6:  "Ghost",
    7:  "Heal",
    11: "Smite",
    12: "Teleport",
    13: "Clarity",
    14: "Ignite",
    21: "Barrier",
    32: "Mark",
}

# ── Riot API helpers ──────────────────────────────────────────
def riot_get(url, params=None, max_retries=5):
    backoff = 1
    for attempt in range(max_retries):
        try:
            r = requests.get(url, headers=HEADERS, params=params, timeout=10)
            if r.status_code == 200:
                return r.json()
            elif r.status_code == 429:
                wait = int(r.headers.get("Retry-After", backoff))
                print(f"  [429] Rate limit. Waiting {wait}s...")
                time.sleep(wait)
                backoff *= 2
            elif r.status_code in (500, 503):
                print(f"  [{r.status_code}] Server error. Waiting {backoff}s...")
                time.sleep(backoff)
                backoff *= 2
            else:
                print(f"  [{r.status_code}] {url}")
                return None
        except requests.exceptions.RequestException as e:
            print(f"  Network error: {e}. Waiting {backoff}s...")
            time.sleep(backoff)
            backoff *= 2
    return None

def get_match_ids(puuid):
    url = f"https://europe.api.riotgames.com/lol/match/v5/matches/by-puuid/{puuid}/ids"
    return riot_get(url, params={"count": MATCHES_PER_PLAYER, "queue": QUEUE_ID}) or []

def get_match_details(match_id):
    url = f"https://europe.api.riotgames.com/lol/match/v5/matches/{match_id}"
    return riot_get(url)

# ── Extract only useful fields from one participant ───────────
def extract_participant(match_data, puuid):
    info = match_data["info"]
    participants = info["participants"]

    for p in participants:
        if p["puuid"] != puuid:
            continue

        # Clean patch: "16.9.771.8383" → "16.9"
        patch = ".".join(info.get("gameVersion", "").split(".")[:2])

        # Item IDs → names
        item_ids = [p.get(f"item{i}", 0) for i in range(6)]
        item_names_map = get_item_names_for_patch(patch)
        items = [item_names_map.get(i, str(i)) for i in item_ids if i != 0]

        # Summoner spells → names
        spell1 = SUMMONER_SPELLS.get(p.get("summoner1Id"), str(p.get("summoner1Id")))
        spell2 = SUMMONER_SPELLS.get(p.get("summoner2Id"), str(p.get("summoner2Id")))

        # Primary keystone rune → name
        try:
            keystone_id = p["perks"]["styles"][0]["selections"][0]["perk"]
            keystone = RUNE_NAMES.get(keystone_id, str(keystone_id))
        except (KeyError, IndexError):
            keystone = "Unknown"

        # Enemy and ally teams
        team_id = p["teamId"]
        enemies = [x["championName"] for x in participants if x["teamId"] != team_id]
        allies  = [x["championName"] for x in participants
                   if x["teamId"] == team_id and x["puuid"] != puuid]

        return {
            "patch":              patch,
            "game_duration_min":  round(info["gameDuration"] / 60, 1),
            "champion":           p["championName"],
            "position":           p["teamPosition"],        # TOP, JUNGLE, MIDDLE, BOTTOM, UTILITY
            "win":                p["win"],
            "kills":              p["kills"],
            "deaths":             p["deaths"],
            "assists":            p["assists"],
            "cs":                 p["totalMinionsKilled"] + p["neutralMinionsKilled"],
            "gold":               p["goldEarned"],
            "champ_level":        p["champLevel"],
            "items":              items,                    # ["Doran's Blade", "Zhonya's Hourglass", ...]
            "summoner_spells":    [spell1, spell2],         # ["Flash", "Ignite"]
            "keystone_rune":      keystone,                 # "Conqueror"
            "enemy_team":         enemies,                  # ["Zed", "LeeSin", ...]
            "ally_team":          allies,                   # ["Thresh", "Jinx", ...]
            "damage_dealt":       p["totalDamageDealtToChampions"],
            "vision_score":       p["visionScore"],
            "kill_participation": round(p["challenges"].get("killParticipation", 0), 2),
            "turret_kills":       p.get("turretKills", 0),
            "first_blood":        p["firstBloodKill"],
        }
    return None

# ── Main ──────────────────────────────────────────────────────
def main(input_csv, output_json):
    all_matches = []
    seen_match_ids = set()

    # Resume support — reload existing data if script was interrupted
    if os.path.exists(output_json):
        with open(output_json, "r", encoding="utf-8") as f:
            all_matches = json.load(f)
        print(f"Resuming — loaded {len(all_matches)} existing records.")

    with open(input_csv, "r", encoding="utf-8") as f:
        players = list(csv.DictReader(f))

    print(f"Processing {len(players)} players...")

    for i, row in enumerate(players):
        puuid = row.get("puuid", "").strip()
        name  = row.get("Name", "")
        if not puuid:
            continue

        print(f"[{i+1}/{len(players)}] {name} — fetching match IDs...")
        match_ids = get_match_ids(puuid)
        time.sleep(1.2)

        new_count = 0
        for match_id in match_ids:
            if match_id in seen_match_ids:
                continue
            seen_match_ids.add(match_id)

            match_data = get_match_details(match_id)
            time.sleep(1.2)
            if not match_data:
                continue

            entry = extract_participant(match_data, puuid)
            if entry:
                all_matches.append(entry)
                new_count += 1

        print(f"  +{new_count} new matches | Total: {len(all_matches)}")

        # Save checkpoint every 50 players
        if (i + 1) % 50 == 0:
            with open(output_json, "w", encoding="utf-8") as f:
                json.dump(all_matches, f, indent=2)
            print(f"  [checkpoint] Saved {len(all_matches)} records.")

    # Final save
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(all_matches, f, indent=2)

    print(f"\nDone. {len(all_matches)} match records saved to {output_json}.")

if __name__ == "__main__":
    # if len(sys.argv) != 3:
    #     print("Usage: python getMatchData.py <puuids.csv> <output.json>")
    #     sys.exit(1)
    # main(sys.argv[1], sys.argv[2])
    main("diamond_puuids_200.csv", "outputttttt.json")