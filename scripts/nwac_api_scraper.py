import requests
import json
import csv
import time
from datetime import datetime
from typing import List, Dict, Optional
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class NWACAvalancheAPIScraper:
    def __init__(self, rate_limit_seconds: float = 0.1):
        self.base_url = "https://api.avalanche.org/v2/public/product"
        self.rate_limit = rate_limit_seconds
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'NWAC Educational Research Project'
        })
    
    def fetch_forecast(self, forecast_id: int) -> Optional[Dict]:
        """Fetch a single forecast by ID"""
        url = f"{self.base_url}/{forecast_id}"
        
        try:
            time.sleep(self.rate_limit)  # Rate limiting
            response = self.session.get(url, timeout=10)
            
            if response.status_code == 200:
                return response.json()
            elif response.status_code == 404:
                logger.debug(f"Forecast {forecast_id} not found (404)")
                return None
            else:
                logger.warning(f"HTTP {response.status_code} for forecast {forecast_id}")
                return None
                
        except requests.exceptions.RequestException as e:
            logger.error(f"Error fetching forecast {forecast_id}: {e}")
            return None
    
    def is_nwac_stevens_pass_forecast(self, forecast_data: Dict) -> bool:
        """Check if forecast is NWAC Stevens Pass forecast"""
        if not forecast_data:
            return False
            
        # Check product type
        if forecast_data.get('product_type') != 'forecast':
            return False
        
        # Check for NWAC via avalanche_center field (more reliable)
        avalanche_center = forecast_data.get('avalanche_center', {})
        if avalanche_center.get('id') != 'NWAC':
            return False
        
        # Check for Stevens Pass in forecast zones
        forecast_zone = forecast_data.get('forecast_zone', [])
        
        stevens_indicators = ['stevens', 'stevens pass', 'stevens-pass']
        
        # Check zones
        for zone in forecast_zone:
            zone_name = zone.get('name', '').lower()
            if any(indicator in zone_name for indicator in stevens_indicators):
                return True
            
        return False
    
    def scan_forecast_range(self, start_id: int, end_id: int, zone_filter: str = "stevens") -> List[Dict]:
        """Scan a range of forecast IDs for NWAC forecasts"""
        forecasts = []
        total_checked = 0
        found_count = 0
        
        logger.info(f"Scanning forecast IDs {start_id} to {end_id} for {zone_filter} forecasts...")
        
        for forecast_id in range(start_id, end_id + 1):
            total_checked += 1
            
            if total_checked % 1000 == 0:
                logger.info(f"Checked {total_checked} IDs, found {found_count} matching forecasts")
            
            forecast_data = self.fetch_forecast(forecast_id)
            
            if forecast_data and self.is_nwac_stevens_pass_forecast(forecast_data):
                found_count += 1
                logger.info(f"Found Stevens Pass forecast: ID {forecast_id}, Date: {forecast_data.get('published_time', 'Unknown')}")
                
                # Add the ID for reference
                forecast_data['api_id'] = forecast_id
                forecasts.append(forecast_data)
        
        logger.info(f"Scan complete: {found_count} Stevens Pass forecasts found out of {total_checked} checked")
        return forecasts
    
    def filter_by_date_range(self, forecasts: List[Dict], start_date: str, end_date: str) -> List[Dict]:
        """Filter forecasts by date range (YYYY-MM-DD format)"""
        start_dt = datetime.strptime(start_date, '%Y-%m-%d')
        end_dt = datetime.strptime(end_date, '%Y-%m-%d')
        
        filtered = []
        for forecast in forecasts:
            published_time = forecast.get('published_time')
            if published_time:
                try:
                    # Parse ISO datetime
                    forecast_dt = datetime.fromisoformat(published_time.replace('Z', '+00:00')).replace(tzinfo=None)
                    if start_dt <= forecast_dt <= end_dt:
                        filtered.append(forecast)
                except (ValueError, AttributeError) as e:
                    logger.warning(f"Could not parse date {published_time}: {e}")
        
        logger.info(f"Filtered {len(filtered)} forecasts within date range {start_date} to {end_date}")
        return filtered
    
    def save_to_json(self, forecasts: List[Dict], filename: str):
        """Save forecasts to JSON file"""
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(forecasts, f, indent=2, ensure_ascii=False)
        logger.info(f"Saved {len(forecasts)} forecasts to {filename}")
    
    def save_to_csv(self, forecasts: List[Dict], filename: str):
        """Save forecasts to CSV file with key fields"""
        if not forecasts:
            logger.warning("No forecasts to save")
            return
        
        fieldnames = [
            'api_id', 'published_time', 'expires_time', 'author', 
            'product_type', 'forecast_zone_names', 'danger_current_upper', 
            'danger_current_middle', 'danger_current_lower', 'bottom_line_text'
        ]
        
        with open(filename, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            
            for forecast in forecasts:
                # Extract zone names
                zone_names = []
                for zone in forecast.get('forecast_zone', []):
                    zone_names.append(zone.get('name', ''))
                
                # Extract danger levels for current day
                danger_upper = danger_middle = danger_lower = "Unknown"
                if forecast.get('danger'):
                    for danger in forecast['danger']:
                        if danger.get('valid_day') == 'current':
                            danger_upper = danger.get('upper', 'Unknown')
                            danger_middle = danger.get('middle', 'Unknown')
                            danger_lower = danger.get('lower', 'Unknown')
                            break
                
                # Clean up bottom_line (remove HTML tags)
                bottom_line = forecast.get('bottom_line', '')
                if bottom_line:
                    import re
                    bottom_line = re.sub(r'<[^>]+>', '', bottom_line)  # Remove HTML tags
                    bottom_line = bottom_line.replace('&nbsp;', ' ').strip()
                
                row = {
                    'api_id': forecast.get('api_id'),
                    'published_time': forecast.get('published_time', ''),
                    'expires_time': forecast.get('expires_time', ''),
                    'author': forecast.get('author', ''),
                    'product_type': forecast.get('product_type', ''),
                    'forecast_zone_names': '; '.join(zone_names),
                    'danger_current_upper': danger_upper,
                    'danger_current_middle': danger_middle,
                    'danger_current_lower': danger_lower,
                    'bottom_line_text': bottom_line
                }
                writer.writerow(row)
        
        logger.info(f"Saved {len(forecasts)} forecasts to {filename}")

def main():
    """Test the API scraper with Stevens Pass data"""
    scraper = NWACAvalancheAPIScraper(rate_limit_seconds=0.05)  # 50ms delay between requests
    
    # Test with a smaller range first
    logger.info("Testing NWAC API scraper with Stevens Pass forecasts...")
    
    # Your provided range for Stevens Pass: 155542 to 166670
    # Let's test with a smaller subset first
    test_start_id = 165000  # Start closer to end for faster testing
    test_end_id = 166670    # Your provided end ID
    
    logger.info(f"Testing with ID range {test_start_id} to {test_end_id}")
    
    # Fetch forecasts
    forecasts = scraper.scan_forecast_range(test_start_id, test_end_id, "stevens")
    
    if forecasts:
        # Filter by date range (Sept 1, 2024 to Aug 31, 2025)
        filtered_forecasts = scraper.filter_by_date_range(
            forecasts, 
            start_date='2024-09-01', 
            end_date='2025-08-31'
        )
        
        # Show sample data
        if filtered_forecasts:
            logger.info(f"Sample forecast data:")
            sample = filtered_forecasts[0]
            logger.info(f"ID: {sample.get('api_id')}")
            logger.info(f"Title: {sample.get('title')}")
            logger.info(f"Published: {sample.get('published_time')}")
            logger.info(f"Author: {sample.get('author')}")
            logger.info(f"Zones: {[z.get('name') for z in sample.get('forecast_zone', [])]}")
        
        # Save data
        scraper.save_to_json(filtered_forecasts, "stevens_pass_forecasts_test.json")
        scraper.save_to_csv(filtered_forecasts, "stevens_pass_forecasts_test.csv")
        
        return filtered_forecasts
    else:
        logger.warning("No Stevens Pass forecasts found in test range")
        return []

if __name__ == "__main__":
    main()