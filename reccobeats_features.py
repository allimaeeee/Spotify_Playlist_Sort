import requests
import spotipy
from spotipy.oauth2 import SpotifyOAuth, SpotifyClientCredentials
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
from tqdm import tqdm
import time
import statistics
import json


def get_song_id(spotify_track_id):
    url = f"https://api.reccobeats.com/v1/track?ids={spotify_track_id}"

    payload = {}
    headers = {
    'Accept': 'application/json'
    } 

    response = requests.request("GET", url, headers=headers, data=payload)
    song_dict = json.loads(response.text)
    if song_dict['content'] == []:
        return None, None
    return song_dict['content'][0]['id'], spotify_track_id

def get_song_features(recco_track_id, spotify_id):
    url = f"https://api.reccobeats.com/v1/track/{recco_track_id}/audio-features"

    payload = {}
    headers = {
    'Accept': 'application/json'
    } 
    
    response = requests.request("GET", url, headers=headers, data=payload)
    feature = response.json()

    if "errors" in feature or "error" in feature:
        print("Audio features API error:", feature)
        return []

    return{
            'spotify_id': spotify_id,
            'recco_id': feature['id'],
            'tempo': feature['tempo'],
            'energy': feature['energy'],
            'valence': feature['valence'],
            'danceability': feature['danceability'],
            'key': feature['key'],
            'loudness': feature['loudness'],
            'mode': feature['mode'],
            'speechiness': feature['speechiness'],
            'acousticness': feature['acousticness'],
            'instrumentalness': feature['instrumentalness'],
            'liveness': feature['liveness']
        }

    return feature_info

def extract_features(tracks):
        track_ids = [item['track']['id'] for item in tracks if item['track']]
        ##Works!
        
        track_info = []
        
        ##track info
        for item in tracks:
            if item['track']:
                track = item['track']
                track_info.append({
                    'spotify_id': track['id'],
                    'name': track['name'],
                    'artist': track['artists'][0]['name'],
                    'album': track['album']['name']
                })

        ##track features
        all_features = []
        for id in tqdm(track_ids):
            recco_id, spotify_id = get_song_id(id)
            if recco_id is None:
                continue
            features = get_song_features(recco_id, spotify_id)
            if features:
                all_features.append(features)
            time.sleep(0.1)
            
        
        #track info & features
        track_df = pd.DataFrame(track_info)
        features_df = pd.DataFrame(all_features)
        
        trackfeature_df = track_df.merge(features_df,
                        on = 'spotify_id',
                        how = 'inner')
        print(f'extracted features for {len(trackfeature_df)} tracks')
        return trackfeature_df
    
