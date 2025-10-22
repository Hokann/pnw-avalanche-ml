import requests
import json
from datetime import datetime, timedelta

def test_nwac_api():
    """Test NWAC API endpoints to understand available data"""
    
    base_url = "https://nwac.us/api/v1"
    
    endpoints = [
        "/avalanches",
        "/observations", 
        "/mountain-weather-forecast",
        "/mountain-weather-region-forecast",
        "/media",
        "/uploads"
    ]
    
    headers = {
        'User-Agent': 'Mozilla/5.0 (Educational Research Project)',
        'Accept': 'application/json'
    }
    
    for endpoint in endpoints:
        print(f"\n{'='*50}")
        print(f"Testing: {base_url}{endpoint}")
        print(f"{'='*50}")
        
        try:
            response = requests.get(f"{base_url}{endpoint}", headers=headers, timeout=10)
            print(f"Status: {response.status_code}")
            
            if response.status_code == 200:
                try:
                    data = response.json()
                    print(f"Response type: {type(data)}")
                    if isinstance(data, list):
                        print(f"List length: {len(data)}")
                        if data:
                            print(f"First item keys: {list(data[0].keys()) if isinstance(data[0], dict) else 'Not a dict'}")
                    elif isinstance(data, dict):
                        print(f"Dict keys: {list(data.keys())}")
                    
                    # Print first few characters of response
                    response_text = json.dumps(data, indent=2)[:500]
                    print(f"Response preview:\n{response_text}...")
                    
                except json.JSONDecodeError:
                    print("Response is not JSON")
                    print(f"Content preview: {response.text[:200]}")
            else:
                print(f"Error: {response.text[:200]}")
                
        except Exception as e:
            print(f"Request failed: {e}")

if __name__ == "__main__":
    test_nwac_api()