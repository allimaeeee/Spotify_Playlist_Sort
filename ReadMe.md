# 🎵 Spotify Playlist Auto-Sorter

An intelligent playlist organization tool that automatically analyzes and sorts your Spotify playlists into smaller, cohesive sub-playlists based on audio characteristics using machine learning.

## 📋 Overview

This tool takes a large Spotify playlist and uses K-means clustering with audio features from Reccobeats API to automatically create organized sub-playlists. Each new playlist groups songs with similar vibes based on 11 audio features including tempo, energy, valence, danceability, and more.

**Example:** A 200-song "Liked Songs" playlist might become:
- "Fast, Intense, Happy Vibes" (45 tracks)
- "Slow, Chill, Mellow Vibes" (38 tracks)
- "Medium, Electronic, Club Vibes" (52 tracks)
- etc.

## ✨ Features

- **Automatic Optimal Clustering**: Uses silhouette analysis to determine the best number of playlists
- **Smart Playlist Naming**: Names playlists based on their top 3 characteristic features
- **Detailed Descriptions**: Each playlist includes feature breakdowns with proportions
- **Batch Processing**: Handles large playlists efficiently with Reccobeats API integration
- **Visualization**: Generates elbow plots and silhouette scores to show clustering quality
- **Spotify Integration**: Automatically creates playlists directly in your Spotify account

## 🔧 Prerequisites

- Python 3.8 or higher
- Spotify Developer account
- Active Spotify Premium or Free account

## 📦 Installation

1. **Clone or download this repository**

2. **Install required packages:**
```bash
pip install spotipy pandas numpy scikit-learn matplotlib tqdm requests --break-system-packages
```

Or use the requirements file:
```bash
pip install -r requirements.txt --break-system-packages
```

## 🔑 Setup

### 1. Get Spotify API Credentials

1. Go to [Spotify Developer Dashboard](https://developer.spotify.com/dashboard)
2. Log in and click "Create App"
3. Fill in the app details:
   - **App name**: Any name (e.g., "Playlist Sorter")
   - **App description**: Any description
   - **Redirect URI**: `http://127.0.0.1:8888/callback`
4. Click "Save"
5. Copy your **Client ID** and **Client Secret**

### 2. Configure Credentials

**Option A: Create a config file (recommended)**

Create a file named `config.py` in the project directory:

```python
CLIENT_ID = 'your_client_id_here'
CLIENT_SECRET = 'your_client_secret_here'
```

**Option B: Enter manually**

Skip the config file and enter credentials when prompted by the script.

## 🚀 Usage

### Basic Usage

1. **Run the script:**
```bash
python playlistsort.py
```

2. **Enter your Spotify playlist ID or URL when prompted:**
   - From URL: `https://open.spotify.com/playlist/37i9dQZF1DXcBWIGoYBM5M`
   - Just the ID: `37i9dQZF1DXcBWIGoYBM5M`
   - Spotify URI: `spotify:playlist:37i9dQZF1DXcBWIGoYBM5M`

3. **Review the analysis:**
   - The script will show the optimal number of playlists
   - View sample tracks from each cluster
   - See the characteristics of each group

4. **Customize (optional):**
   - Press Enter to accept the suggested number of playlists
   - Or enter a custom number (2-20)

5. **Create playlists:**
   - Type `y` to create playlists on Spotify
   - Type `n` to just save the analysis to CSV

6. **Authenticate:**
   - A browser window will open
   - Log in to Spotify and authorize the app
   - Return to the terminal to see progress

### Finding Your Playlist ID

**Method 1: From Spotify Desktop/Web**
1. Right-click on your playlist
2. Share → Copy Link to Playlist
3. Paste the entire URL when prompted

**Method 2: From Spotify Mobile**
1. Tap the three dots (•••) on your playlist
2. Share → Copy Link
3. Paste the entire URL when prompted

## 🎼 How It Works

### 1. Feature Extraction
- Retrieves all tracks from your playlist
- Fetches audio features from Reccobeats API for each track:
  - **Tempo**: Speed in BPM
  - **Energy**: Intensity (0-1)
  - **Valence**: Positivity/happiness (0-1)
  - **Danceability**: Rhythm suitability (0-1)
  - **Key**: Musical key
  - **Loudness**: Overall volume in dB
  - **Mode**: Major or minor
  - **Speechiness**: Presence of spoken words (0-1)
  - **Acousticness**: Acoustic vs. electric (0-1)
  - **Instrumentalness**: Vocal vs. instrumental (0-1)
  - **Liveness**: Live recording likelihood (0-1)

### 2. Clustering Analysis
- Standardizes all features using StandardScaler
- Tests 2-20 cluster configurations
- Calculates silhouette scores for each
- Recommends optimal number based on highest score

### 3. Playlist Generation
- Groups tracks into clusters
- Analyzes each cluster's characteristics:
  - Calculates average values for all features
  - Determines categories (e.g., Fast/Medium/Slow tempo)
  - Identifies top 3 defining features
- Creates descriptive playlist names
- Generates detailed descriptions with feature proportions

### 4. Spotify Integration
- Creates private playlists in your account
- Adds tracks in batches of 100 (Spotify's limit)
- Includes metadata and descriptions

## 📊 Output Files

The script generates several files:

- **sorted_tracks.csv**: All tracks with their features and assigned cluster
- **created_playlists.csv**: Summary of created playlists with URLs
- **Console Output**: Real-time progress and playlist characteristics

## 🎨 Feature Categories

The tool categorizes songs using these labels:

| Feature | Categories |
|---------|-----------|
| **Tempo** | Slow (<80 BPM), Medium (80-140 BPM), Fast (>140 BPM) |
| **Energy** | Chill (<0.3), Somewhat Chill (0.3-0.5), Somewhat Intense (0.5-0.7), Intense (>0.7) |
| **Valence** | Angsty (<0.3), Mellow (0.3-0.5), Happy (0.5-0.7), Euphoric (>0.7) |
| **Danceability** | Ballad (<0.3), Vibey (0.3-0.5), Party (0.5-0.7), Club (>0.7) |
| **Loudness** | Quiet (<-10 dB), Medium (-10 to -5 dB), Loud (>-5 dB) |
| **Mode** | Minor (0), Major (1) |
| **Key** | Musical keys (C, C#, D, etc.) |
| **Speechiness** | Sing-along (<0.33), Rap (0.33-0.66), Spoken-word (>0.66) |
| **Acousticness** | Electronic (<0.33), Mixed Electric (0.33-0.66), Acoustic (>0.66) |
| **Instrumentalness** | Sing-along (<0.5), Instrumental (>0.5) |
| **Liveness** | Studio (<0.8), Live (>0.8) |

## 🐛 Troubleshooting

### Common Issues

**"HTTP 401 Unauthorized"**
- Your access token expired
- Delete the `.cache` file and run again
- Re-authenticate when prompted

**"HTTP 429 Too Many Requests"**
- Spotify API rate limit reached
- Wait a few minutes and try again
- The script includes delays to minimize this

**"KeyError: 'id'" or track-related errors**
- Some tracks may not be available in Reccobeats
- The script automatically skips unavailable tracks
- Check the console for "Warning: Skipped X invalid IDs"

**Few or no tracks in playlists**
- Reccobeats may not have data for all tracks
- Try with a different playlist
- Check that tracks are available on Spotify

**"No module named 'config'"**
- Either create a `config.py` file with your credentials
- Or enter credentials manually when prompted

### Debug Mode

The script includes debug output showing:
- DataFrame structure and sample IDs
- Cluster characteristics
- Invalid track IDs
- Playlist creation progress

## 📁 Project Structure

```
playlist-sorter/
├── playlistsort.py          # Main script
├── reccobeats_features.py   # Feature extraction module
├── config.py                # Your API credentials (create this)
├── README.md                # This file
├── requirements.txt         # Python dependencies
├── sorted_tracks.csv        # Output: tracks with clusters
└── created_playlists.csv    # Output: playlist metadata
```

## ⚙️ Configuration Options

You can modify these in `playlistsort.py`:

```python
max_clusters = 20        # Maximum number of playlists to test
bound = 0.1             # Feature similarity threshold (0.0-1.0)
```

## 🔒 Privacy & Data

- All processing happens locally on your machine
- Playlist names and data are only sent to Spotify API
- Audio features are fetched from Reccobeats API
- No data is stored or shared with third parties
- Created playlists are private by default

## 🙏 Credits

- **Spotify Web API**: For playlist and track data
- **Reccobeats API**: For advanced audio feature analysis
- **Spotipy**: Python library for Spotify Web API
- **scikit-learn**: Machine learning clustering algorithms

## 📝 License

This project is for educational and personal use. Please respect Spotify's and Reccobeats' Terms of Service.

## 🤝 Contributing

Found a bug? Have a feature suggestion? Feel free to:
- Open an issue
- Submit a pull request
- Share your experience!

## ✨ Tips for Best Results

1. **Playlist Size**: Works best with 50-500 tracks
2. **Diverse Music**: More varied playlists create better clusters
3. **Custom Numbers**: Experiment with different cluster counts
4. **Regular Updates**: Re-run periodically as your music taste evolves
5. **Combine & Refine**: Merge similar playlists or re-cluster subsets

---

**Enjoy your perfectly organized music! 🎧**