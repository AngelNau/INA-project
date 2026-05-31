import os
import sys
import csv
import json
import time
import requests

API_KEY = "RGAPI-0e01cf66-1ffe-4796-8770-351eff2902f9"
if not API_KEY:
    raise ValueError("Set RIOT_API_KEY environment variable.")

HEADERS = {"X-Riot-Token": API_KEY}
MATCHES_PER_PLAYER = 25
QUEUE_ID = 420  # Ranked Solo/Duo only

# --- Configurable constants --------------------------------------------------
SAVE_EVERY = 50                    # write output every N newly extracted matches
# -----------------------------------------------------------------------------

def riot_get(url, params=None, max_retries=5):
    """Generic Riot API GET with rate limit handling."""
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

def extract_participant(match_data, puuid):
    """Extract only the fields we need, plus match_id and puuid."""
    info = match_data["info"]
    participants = info["participants"]
    match_id = match_data["metadata"]["matchId"]

    for p in participants:
        if p["puuid"] != puuid:
            continue

        items = [p.get(f"item{i}", 0) for i in range(6)]
        items = [i for i in items if i != 0]

        team_id = p["teamId"]
        enemies = [x["championName"] for x in participants if x["teamId"] != team_id]
        allies = [x["championName"] for x in participants
                  if x["teamId"] == team_id and x["puuid"] != puuid]

        raw_patch = info.get("gameVersion", "")
        patch = ".".join(raw_patch.split(".")[:2]) if raw_patch else ""

        return {
            "match_id":          match_id,
            "puuid":             puuid,
            "patch":             patch,
            "game_duration_min": round(info["gameDuration"] / 60, 1),
            "champion":          p["championName"],
            "position":          p["teamPosition"],
            "win":               p["win"],
            "kills":             p["kills"],
            "deaths":            p["deaths"],
            "assists":           p["assists"],
            "cs":                p["totalMinionsKilled"] + p["neutralMinionsKilled"],
            "gold":              p["goldEarned"],
            "items":             items,
            "enemy_team":        enemies,
            "ally_team":         allies,
            "damage_dealt":      p["totalDamageDealtToChampions"],
            "vision_score":      p["visionScore"],
            "first_blood":       p["firstBloodKill"],
        }
    return None

def main(input_csv, output_json, match_ids_file):
    # Load players
    with open(input_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        players = list(reader)

    print(f"Processing {len(players)} players...")

    # Step 1: collect match IDs (or load cached IDs)
    if os.path.exists(match_ids_file):
        print(f"Loading cached match IDs from {match_ids_file} ...")
        with open(match_ids_file, "r", encoding="utf-8") as f:
            player_match_ids = json.load(f)
    else:
        player_match_ids = {}

        for i, row in enumerate(players):
            puuid = row.get("puuid", "").strip()
            name = row.get("Name", "")
            if not puuid:
                continue
            print(f"[{i+1}/{len(players)}] {name} — fetching match IDs...")
            ids = get_match_ids(puuid)
            time.sleep(1.2)
            player_match_ids[puuid] = ids

        with open(match_ids_file, "w", encoding="utf-8") as f:
            json.dump(player_match_ids, f, indent=2)
        print(f"Saved match IDs to {match_ids_file}.")

    # Build a stable, de-duplicated match list in player+match order
    unique_match_ids = []
    seen_match_ids = set()
    for row in players:
        puuid = row.get("puuid", "").strip()
        if not puuid:
            continue
        for mid in player_match_ids.get(puuid, []):
            if mid in seen_match_ids:
                continue
            seen_match_ids.add(mid)
            unique_match_ids.append(mid)

    print(f"Found {len(unique_match_ids)} unique matches across all players.")

    # Build inverse mapping: match_id -> list of puuids who played it
    match_to_puuids = {}
    for puuid, mids in player_match_ids.items():
        for mid in mids:
            match_to_puuids.setdefault(mid, []).append(puuid)

    # Step 2: load already extracted records (if any)
    all_matches = []
    processed_matches = set()   # match_id
    last_match_id = None
    if os.path.exists(output_json):
        print(f"Loading existing extracted matches from {output_json} ...")
        with open(output_json, "r", encoding="utf-8") as f:
            all_matches = json.load(f)
        deduped_matches = []
        for rec in all_matches:
            key = rec.get("match_id")
            if not key or key in processed_matches:
                continue
            processed_matches.add(key)
            deduped_matches.append(rec)
        all_matches = deduped_matches
        if all_matches:
            last_match_id = all_matches[-1].get("match_id")
        print(
            f"  Loaded {len(all_matches)} records, {len(processed_matches)} unique match_ids."
        )

    start_index = 0
    if processed_matches:
        for i, mid in enumerate(unique_match_ids):
            if mid not in processed_matches:
                start_index = i
                break
        else:
            start_index = len(unique_match_ids)
        print(
            "Resuming from match index "
            f"{start_index + 1}/{len(unique_match_ids)} "
            f"({len(processed_matches)} already saved)."
        )

    # Step 3: process missing match records
    total_matches = len(unique_match_ids)
    new_records_count = 0

    for idx, match_id in enumerate(unique_match_ids[start_index:], start_index + 1):
        if match_id in processed_matches:
            continue
        # Which players need this match?
        puuids_for_match = match_to_puuids.get(match_id, [])
        if not puuids_for_match:
            continue

        print(f"  Fetching match {idx}/{total_matches}: {match_id}")
        match_data = get_match_details(match_id)
        time.sleep(1.2)

        if not match_data:
            print(f"    Failed to fetch match {match_id}, skipping.")
            continue

        # Extract one record per match_id
        entry = None
        for puuid in puuids_for_match:
            entry = extract_participant(match_data, puuid)
            if entry:
                break

        if entry:
            all_matches.append(entry)
            processed_matches.add(match_id)
            new_records_count += 1

        # Save incrementally
        if new_records_count % SAVE_EVERY == 0:
            with open(output_json, "w", encoding="utf-8") as f:
                json.dump(all_matches, f, indent=2)
            print(f"    (Saved {len(all_matches)} total records to {output_json})")

    # Final save
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(all_matches, f, indent=2)

    print(f"\nDone. {len(all_matches)} total match records saved to {output_json} ({new_records_count} new).")

if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python getMatchData.py <puuids.csv> <output.json> <match_ids.json>")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2], sys.argv[3])