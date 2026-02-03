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

try:
    from config import CLIENT_ID, CLIENT_SECRET
    USE_CONFIG = True
except ImportError:
    USE_CONFIG = False
    
from reccobeats_features import extract_features


class PlaylistSorter:
    ##Sorts playlist using Spotify's audio features
    def __init__(self, client_id, client_secret, redirect_uri = 'http://127.0.0.1:8888/callback'):
        self.client_id = client_id
        self.client_secret = client_secret
        self.redirect_uri = redirect_uri
        
        ##access playlist to sort
        self.sp_read = spotipy.Spotify(auth_manager = SpotifyClientCredentials(
            client_id = client_id,
            client_secret = client_secret))
        
        ##create new playlist
        self.sp_write = None
        self.extract_features = extract_features
        
        
    
    def get_playlist_tracks(self, playlist_id):
        tracks = []
        results = self.sp_read.playlist_items(playlist_id)
        tracks.extend(results['items'])
        
        while results['next']:
            results = self.sp_read.next(results)
            tracks.extend(results['items'])  
        print(f"Found {len(tracks)} tracks")
        return tracks
        
    
    def find_num_clusters(self, features_df, max_clusters = 20):
        """Finding the optimal number of clusters using 
        elbow method and silhouette score for k-means clustering"""
        feature_cols = ['tempo', 'energy', 'valence', 'danceability', 'key', 
                        'loudness', 'mode','speechiness', 'acousticness', 
                        'instrumentalness', 'liveness']
        X = features_df[feature_cols].values
        ## standardize feature scores
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        inertias = []
        silhouette_scores = []
        K_range = range(2, min(max_clusters + 1, len(features_df)//10))    
        for k in K_range:
            kmeans = KMeans(n_clusters = k, random_state = 42, n_init = 10)
            kmeans.fit(X_scaled)
            inertias.append(kmeans.inertia_)
            score = silhouette_score(X_scaled, kmeans.labels_)
            silhouette_scores.append(score)
            print(f'k = {k}: silhouette score = {score:.3f}')
            
        best_k = K_range[np.argmax(silhouette_scores)]
        best_score = max(silhouette_scores)
        
        print(f'Best num of playlists: {best_k}')
        print(f'with silhouette score: {best_score:.3f}')
        
        self._plot_clustering_analysis(K_range, 
                                       inertias, silhouette_scores, best_k)
        return best_k, X_scaled, scaler
    
    def _plot_clustering_analysis(self, K_range, inertias, 
                                  silhouette_scores, best_K):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Elbow plot
        ax1.plot(K_range, inertias, 'bo-')
        ax1.axvline(x=best_K, color='red', linestyle='--', label=f'Optimal k={best_K}')
        ax1.set_xlabel('Number of Playlists (k)')
        ax1.set_ylabel('Inertia')
        ax1.set_title('Elbow Method')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Silhouette plot
        ax2.plot(K_range, silhouette_scores, 'ro-')
        ax2.axvline(x=best_K, color='red', linestyle='--', label=f'Optimal k={best_K}')
        ax2.set_xlabel('Number of Playlists (k)')
        ax2.set_ylabel('Silhouette Score')
        ax2.set_title('Silhouette Analysis')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.close()
        
    
    def cluster_tracks(self, features_df, n_clusters, X_scaled):
        """Clustering tracks based on best k cluster"""
        kmeans = KMeans(n_clusters, random_state = 42, n_init = 20)
        features_df['cluster'] = kmeans.fit_predict(X_scaled)
        
        print("Playlist Characteristics:")
        
        for i in range(n_clusters):
            cluster_tracks = features_df[features_df['cluster'] == i]
            mode_pct = (cluster_tracks['mode'].sum() / len(cluster_tracks)) * 100

            print(f"\nPlaylist {i+1} ({len(cluster_tracks)} tracks):")
            print(f"  Average Tempo: {cluster_tracks['tempo'].mean():.0f} BPM")
            print(f"  Average Energy: {cluster_tracks['energy'].mean():.2f}")
            print(f"  Average Danceability: {cluster_tracks['danceability'].mean():.2f}")
            print(f"  Average Valence (mood): {cluster_tracks['valence'].mean():.2f}")
            print(f"  Key Mode: {mode_pct:.0f}% Major, {100-mode_pct:.0f}% Minor")
            
            print("  Sample tracks:")
            for _, track in cluster_tracks.head(5).iterrows():
                print(f".   • {track['name']} - {track['artist']}")
        
        return features_df
    
    
    def authenticate_playlist_creation(self):
        """Authenticate program to create playlists"""
        scope = "playlist-modify-public playlist-modify-private"
        self.sp_write = spotipy.Spotify(auth_manager=SpotifyOAuth(
            client_id = self.client_id,
            client_secret = self.client_secret,
            redirect_uri = self.redirect_uri,
            scope = scope,
            open_browser = True
        ))
        print("Successful authentication")
        
    
    def create_playlists_on_spotify(self, features_df):
        if not self.sp_write:
            print("Need authentication to create playlists...")
            self.authenticate_playlist_creation()
            
        user_id = self.sp_write.current_user()['id']
        n_clusters = features_df['cluster'].nunique()
        
        created_playlists = []
        ## Creating name
        for i in range(n_clusters):
            cluster_tracks = features_df[features_df['cluster'] == i]
            
            ##Categories:
            avg_tempo = cluster_tracks['tempo'].mean()
            avg_energy = cluster_tracks['energy'].mean()
            avg_valence = cluster_tracks['valence'].mean()
            avg_danceability = cluster_tracks['danceability'].mean()
            mode_key = statistics.mode(cluster_tracks['key'])
            avg_loudness = cluster_tracks['loudness'].mean()
            avg_mode = cluster_tracks['mode'].mean()
            avg_speech = cluster_tracks['speechiness'].mean()
            avg_acousticness = cluster_tracks['acousticness'].mean()
            avg_instrumentalness = cluster_tracks['instrumentalness'].mean()
            avg_liveness = cluster_tracks['liveness'].mean()

            
            if avg_tempo >= 140:
                tempo_cat = "Fast"
            elif avg_tempo <= 80:
                tempo_cat = "Slow"
            else:
                tempo_cat = "Medium"
                
            if avg_energy >= 0.7:
                energy_cat = "Intense"
            elif avg_energy < 0.7 and avg_energy >= 0.5:
                energy_cat = "Somewhat Intense"
            elif avg_energy < 0.5 and avg_energy >= 0.3:
                energy_cat = "Somewhat Chill"
            else: 
                energy_cat = "Chill"
                
            if avg_valence >= 0.7:
                valence_cat = "Euphoric"
            elif avg_valence < 0.7 and avg_valence >= 0.5:
                valence_cat = "Happy"
            elif avg_valence < 0.5 and avg_valence >= 0.3:
                valence_cat = "Mellow"
            else: 
                valence_cat = "Angsty"
            
            if avg_danceability >= 0.7:
                danceability_cat = "Club"
            elif avg_danceability < 0.7 and avg_danceability >= 0.5:
                danceability_cat = "Party"
            elif avg_danceability < 0.5 and avg_danceability >= 0.3:
                danceability_cat = "Vibey"
            else: 
                danceability_cat = "Ballad"
                
                
            if mode_key == 0:
                key_cat = "C"
            elif mode_key == 1:
                key_cat = "C#"
            elif mode_key == 2:
                key_cat = "D"
            elif mode_key == 3:
                key_cat = "D#"
            elif mode_key == 4:
                key_cat = "E"
            elif mode_key == 5:
                key_cat = "F"
            elif mode_key == 6:
                key_cat = "F#"
            elif mode_key == 7:
                key_cat = "G"
            elif mode_key == 8:
                key_cat = "G#"
            elif mode_key == 9:
                key_cat = "A"
            elif mode_key == 10:
                key_cat = "A#"
            else:
                key_cat = "B"
                
            
            if avg_loudness > -10:
                loudness_cat = "Loud"
            elif avg_loudness <= -10 and avg_loudness > -30:
                loudness_cat = "Inside Voice"
            elif avg_loudness <= -30 and avg_loudness > -50:
                loudness_cat = "Whisper"
            else: 
                loudness_cat = "Shh"

            
            
            if avg_mode >= 0.7:
                mode_cat = "Major Key"
            elif avg_mode < 0.6 and avg_mode >= 0.4:
                mode_cat = "Mixed Key"
            else: 
                mode_cat = "Minor Key"
            
            if avg_speech >= 0.66:
                speech_cat = "Podcast"
            elif avg_speech < 0.66 and avg_speech >= 0.33:
                speech_cat = "Rap"
            else:
                speech_cat = "Sing-along"
                
            
            if avg_acousticness > 0.66:
                acousticness_cat = "Acoustic"
            elif avg_acousticness <= 0.66 and avg_acousticness >= 0.33:
                acousticness_cat = "Mixed Electric"
            else:
                acousticness_cat = "Electronic"
                
            
            if avg_instrumentalness > 0.5:
                instrumentalness_cat = "Instrumental"
            else:
                instrumentalness_cat = "Sing-along"
                
            if avg_liveness > 0.8:
                liveness_cat = "Live"
            else:
                liveness_cat = "Studio"
                            
            cats = [tempo_cat, energy_cat, valence_cat, danceability_cat,
                    loudness_cat, mode_cat, speech_cat, 
                    acousticness_cat, instrumentalness_cat, liveness_cat]
            
            feature_cols = ['tempo', 'energy', 'valence', 'danceability', 
                    'loudness', 'mode','speechiness', 'acousticness', 
                    'instrumentalness', 'liveness']
            
            avgs = [avg_tempo, avg_energy, avg_valence, avg_danceability,
                    avg_loudness, avg_mode, avg_speech, 
                    avg_acousticness, avg_instrumentalness, avg_liveness]



            ## Want to choose top three features to name playlist
            tops = []
            all_prop = []
            bound = 0.1

            for j in range(len(feature_cols)):
                in_range = ((cluster_tracks[feature_cols[j]] <= avgs[j] + bound) 
                    & (cluster_tracks[feature_cols[j]]) >= avgs[j] - bound)
                proportion = in_range.sum() / len(cluster_tracks)
                all_prop.append((feature_cols[j], cats[j], proportion))
                if proportion >= 0.7:
                    tops.append((cats[j], proportion))
            
            in_range_key = ((cluster_tracks['key'] <= mode_key + 1)
                            & cluster_tracks['key'] >= mode_key - 1)
            proportion_key = in_range_key.sum() / len(cluster_tracks)
            all_prop.append(('key', key_cat, proportion_key))
            if proportion_key >= 0.7:
                tops.append((key_cat, proportion_key))

            if len(tops) == 0:
                playlist_name = f'Auto-Sorted Playlist #{i+1}'
            else:
                # Remove duplicates while preserving the highest proportion for each category
                unique_tops = {}
                for cat, prop in tops:
                    if cat not in unique_tops or prop > unique_tops[cat]:
                        unique_tops[cat] = prop
                
                # Convert back to list of tuples and sort by proportion
                unique_tops_list = [(cat, prop) for cat, prop in unique_tops.items()]
                unique_tops_list.sort(key=lambda x: x[1], reverse=True)
                
                # Take top 3
                top_3 = unique_tops_list[:3]
                
                # Create name based on how many unique features we have
                if len(top_3) >= 3:
                    playlist_name = f'{top_3[0][0]}, {top_3[1][0]}, {top_3[2][0]} Vibes'
                elif len(top_3) == 2:
                    playlist_name = f'{top_3[0][0]} & {top_3[1][0]} Vibes'
                elif len(top_3) == 1:
                    playlist_name = f'{top_3[0][0]} Vibes'
                else:
                    playlist_name = f'Auto-Sorted Playlist #{i+1}'
            
            # Ensure playlist name is valid (not empty, not too long)
            if not playlist_name or len(playlist_name.strip()) == 0:
                playlist_name = f'Auto-Sorted Playlist #{i+1}'
            playlist_name = playlist_name[:100].strip()  # Spotify's name limit
            
            # Debug: Show selected categories with clean formatting
            if len(tops) > 0:
                unique_tops_preview = {}
                for cat, prop in tops:
                    if cat not in unique_tops_preview or prop > unique_tops_preview[cat]:
                        unique_tops_preview[cat] = prop
                top_cats = sorted(unique_tops_preview.items(), key=lambda x: x[1], reverse=True)[:3]
                print(f"  Top categories for playlist {i+1}: {[(cat, f'{prop:.0%}') for cat, prop in top_cats]}")

            description_lines = []
            for (feature, cat, prop) in all_prop:
                if prop >= 0.10:
                    description_lines.append(f"{cat}: {prop:.0%}")  # Format as percentage

            features_text = " | ".join(description_lines)
            description = f"{len(cluster_tracks)} tracks - {features_text}"  
            if len(description) > 300:
                description = description[:297] + "..."   
            
            print(description)
            clean_track_ids = []
            invalid_ids = []  


            
            try:
                playlist = self.sp_write.user_playlist_create(
                    user = user_id,
                    name = playlist_name,
                    public = False,
                    description = description
                )
            except Exception as e:
                print(f"Error creating playlist '{playlist_name}': {e}")
                print(f"Name length: {len(playlist_name)}, Description length: {len(description)}")
                print(f"Attempting with simplified name...")
                # Fallback to simple name
                playlist_name = f'Playlist {i+1}'
                playlist = self.sp_write.user_playlist_create(
                    user = user_id,
                    name = playlist_name,
                    public = False,
                    description = description
                )
            
            for tid in cluster_tracks['spotify_id'].values:
                # Skip if None or NaN
                if pd.isna(tid) or tid is None:
                    invalid_ids.append('None/NaN')
                    continue
                
                # Convert to string and clean
                tid_str = str(tid).strip()
                original_tid = tid_str
                
                # Extract just the ID if it's already a URI or URL
                if 'spotify:track:' in tid_str:
                    tid_str = tid_str.split('spotify:track:')[-1]
                elif 'open.spotify.com/track/' in tid_str:
                    tid_str = tid_str.split('open.spotify.com/track/')[-1].split('?')[0]
                
                # Only add if it looks like a valid Spotify ID (22 alphanumeric characters)
                if tid_str and len(tid_str) == 22:
                    clean_track_ids.append(tid_str)
                else:
                    invalid_ids.append(f"{original_tid} (len={len(tid_str)})")
            
            if invalid_ids and len(invalid_ids) <= 5:
                print(f"  Warning: Skipped {len(invalid_ids)} invalid IDs: {invalid_ids}")
            elif invalid_ids:
                print(f"  Warning: Skipped {len(invalid_ids)} invalid IDs (first 3): {invalid_ids[:3]}")
            
            print(f"  Adding {len(clean_track_ids)} valid tracks to playlist")
            
            # Add tracks in batches of 100
            for h in range(0, len(clean_track_ids), 100):
                batch = clean_track_ids[h:h+100]
                self.sp_write.playlist_add_items(playlist['id'], batch)
                        
            created_playlists.append({
                'name': playlist_name,
                'id': playlist['id'],
                'url': playlist['external_urls']['spotify'],
                'track_count': len(clean_track_ids),  # Actual tracks added
                'description': description,
                'vibes': [(cat, float(prop)) for cat, prop in tops],  # Convert numpy to Python float
                'all_features': [(feat, cat, float(prop)) for feat, cat, prop in all_prop]  # Convert numpy to Python float
            })                       
                    
            print(f"Created: {playlist_name} - {len(cluster_tracks)} tracks")   
            
        return created_playlists  
    
    def save_results(self, features_df, created_playlists):
        features_df.to_csv('sorted_tracks.csv', index = False)
        playlist_df = pd.DataFrame(created_playlists)
        playlist_df.to_csv('created_playlists.csv', index= False)
        for playlist in created_playlists:
            print(f"\n {playlist['name']}")
            print(f"   Tracks: {playlist['track_count']}")
            print(f"   URL: {playlist['url']}")
            print(f"   Features: {playlist['description']}")
            
            # Format vibes cleanly
            if playlist['vibes']:
                vibes_formatted = ', '.join([f"{cat} ({prop:.0%})" for cat, prop in playlist['vibes']])
                print(f"   Top Vibes: {vibes_formatted}")            
            
            
def main():
    print("""
    ╔══════════════════════════════════════════════════════════╗
    ║     Simplified Playlist Sorter - Spotify Features Only   ║
    ║     Automatically finds optimal number of playlists      ║
    ╚══════════════════════════════════════════════════════════╝
    """)
    
    # Configuration
    if USE_CONFIG:
        client_id = CLIENT_ID
        client_secret = CLIENT_SECRET
        print("✓ Using credentials from config.py")
    else:
        client_id = input("Enter your Spotify Client ID: ").strip()
        client_secret = input("Enter your Spotify Client Secret: ").strip()    
    
    PLAYLIST_ID = input("Enter your playlist ID: ").strip()
    
    if 'spotify:playlist:' in PLAYLIST_ID:
        PLAYLIST_ID = PLAYLIST_ID.split('spotify:playlist:')[1]
    elif 'open.spotify.com/playlist/' in PLAYLIST_ID:
        PLAYLIST_ID = PLAYLIST_ID.split('open.spotify.com/playlist/')[1].split('?')[0]
    
    # Initialize sorter
    sorter = PlaylistSorter(client_id, client_secret)
    
    # Step 1: Get playlist tracks
    tracks = sorter.get_playlist_tracks(PLAYLIST_ID)
    
    # Step 2: Extract Spotify features
    features_df = sorter.extract_features(tracks)
    
    # Step 3: Find optimal number of clusters
    best_K, X_scaled, scaler = sorter.find_num_clusters(features_df)
    
    # Ask user for confirmation
    print(f"\nProceed with {best_K} playlists?")
    custom = input("Press Enter to continue, or enter a different number (2-20): ").strip()
    if custom and custom.isdigit():
        best_K = int(custom)
    
    # Step 4: Cluster tracks
    features_df = sorter.cluster_tracks(features_df, best_K, X_scaled)
    
    # Step 5: Create playlists
    create = input("\nCreate these playlists on Spotify? (y/n): ").strip().lower()
    
    if create == 'y':
        created_playlists = sorter.create_playlists_on_spotify(features_df)
        sorter.save_results(features_df, created_playlists)
    else:
        features_df.to_csv('sorted_tracks.csv', index=False)
        print("\n Saved sorted_tracks.csv (playlists not created)")
    
    print("\n Done! Check your Spotify account for new playlists.")


if __name__ == "__main__":
    main()        
            
    
    

    
    
    
    

