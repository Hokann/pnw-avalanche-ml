import requests
from bs4 import BeautifulSoup
import csv
from datetime import datetime, timedelta
import time
import json

def scrape_nwac_historical_forecasts(start_date, end_date):
    """
    Scrape NWAC forecasts from their website and save to CSV
    """
    print("Attempting to scrape NWAC forecast data from website...")
    
    # Convert string dates to datetime
    start = datetime.strptime(start_date, '%Y-%m-%d')
    end = datetime.strptime(end_date, '%Y-%m-%d')
    
    forecast_data = []
    current_date = start
    
    # NWAC zones
    zones = [
        'west-slopes-north',
        'west-slopes-central', 
        'west-slopes-south',
        'stevens-pass',
        'snoqualmie-pass',
        'east-slopes-north',
        'east-slopes-central',
        'east-slopes-south',
        'mt-hood'
    ]
    
    while current_date <= end:
        date_str = current_date.strftime('%Y-%m-%d')
        print(f"\nFetching data for {date_str}...")
        
        for zone in zones:
            url = f"https://nwac.us/avalanche-forecast/#{zone}"
            
            try:
                # Add headers to avoid being blocked
                headers = {
                    'User-Agent': 'Mozilla/5.0 (Educational Research Project) contact@example.com'
                }
                
                response = requests.get(url, headers=headers, timeout=10)
                
                if response.status_code == 200:
                    soup = BeautifulSoup(response.text, 'html.parser')
                    
                    # Try to find JSON data embedded in the page
                    scripts = soup.find_all('script')
                    for script in scripts:
                        if script.string and 'forecast' in script.string.lower():
                            # Try to extract JSON data from script tags
                            try:
                                # This is a common pattern where data is embedded
                                script_text = script.string
                                if 'var forecast' in script_text or 'window.forecast' in script_text:
                                    print(f"  ✓ Found potential forecast data for {zone}")
                                    # You would parse the JavaScript here
                            except:
                                pass
                    
                    # Also try to find danger ratings in HTML elements
                    # Common class names for danger ratings (adjust based on actual HTML)
                    danger_elements = soup.find_all(class_=['danger-rating', 'danger', 'rating'])
                    
                    if danger_elements:
                        print(f"  ✓ Found {len(danger_elements)} danger elements for {zone}")
                    
                    # Add to forecast data (placeholder structure)
                    forecast_data.append({
                        'date': date_str,
                        'zone': zone,
                        'url': url,
                        'html_length': len(response.text)
                    })
                    
                time.sleep(1)  # Be polite, don't hammer the server
                
            except Exception as e:
                print(f"  ✗ Error with {zone}: {e}")
                
        current_date += timedelta(days=1)
    
    # Write to CSV
    if forecast_data:
        print(f"\n{'='*60}")
        print(f"Writing {len(forecast_data)} records to CSV...")
        print(f"{'='*60}")
        
        with open('avalanche_forecast_scraped.csv', 'w', newline='', encoding='utf-8') as csvfile:
            fieldnames = ['date', 'zone', 'url', 'html_length']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            writer.writeheader()
            writer.writerows(forecast_data)
        
        print(f"✓ Data saved to avalanche_forecast_scraped.csv")
        print(f"  Total records: {len(forecast_data)}")
    else:
        print("No data collected!")
    
    return forecast_data

# Run it
data = scrape_nwac_historical_forecasts('2024-09-01', '2024-09-07')

# Show summary
print(f"\n{'='*60}")
print("Summary:")
print(f"{'='*60}")
print(f"Total records collected: {len(data)}")
if data:
    print(f"Date range: {data[0]['date']} to {data[-1]['date']}")
    print(f"Zones covered: {len(set(d['zone'] for d in data))}")