import requests
import json
import csv
import time
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Set, Tuple
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class NWACGapBasedScraper:
    def __init__(self, rate_limit_seconds: float = 0.05):
        self.base_url = "https://api.avalanche.org/v2/public/product"
        self.rate_limit = rate_limit_seconds
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'NWAC Educational Research Project'
        })
        
        # Gap analysis from your data
        self.average_gap = 78
        self.gap_tolerance = 25
        self.max_gap = 102
        self.min_gap = 57
        
        # Performance tracking
        self.requests_made = 0
        self.forecasts_found = 0
        self.start_time = None
    
    def fetch_forecast(self, forecast_id: int) -> Optional[Dict]:
        """Fetch a single forecast by ID with performance tracking"""
        url = f"{self.base_url}/{forecast_id}"
        
        try:
            time.sleep(self.rate_limit)
            self.requests_made += 1
            
            if self.requests_made % 50 == 0:
                elapsed = time.time() - self.start_time if self.start_time else 0
                logger.info(f"Progress: {self.requests_made} requests, {self.forecasts_found} found, {elapsed:.1f}s elapsed")
            
            response = self.session.get(url, timeout=10)
            
            if response.status_code == 200:
                return response.json()
            elif response.status_code == 404:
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
        
        # Check for NWAC via avalanche_center field
        avalanche_center = forecast_data.get('avalanche_center', {})
        if avalanche_center.get('id') != 'NWAC':
            return False
        
        # Check for Stevens Pass in forecast zones
        forecast_zone = forecast_data.get('forecast_zone', [])
        stevens_indicators = ['stevens', 'stevens pass', 'stevens-pass']
        
        for zone in forecast_zone:
            zone_name = zone.get('name', '').lower()
            if any(indicator in zone_name for indicator in stevens_indicators):
                return True
            
        return False
    
    def search_local_range(self, center_id: int, search_range: int = 25) -> List[Dict]:
        """Search ±range around a center ID for Stevens Pass forecasts"""
        found_forecasts = []
        
        for offset in range(-search_range, search_range + 1):
            test_id = center_id + offset
            if test_id <= 0:
                continue
                
            forecast_data = self.fetch_forecast(test_id)
            
            if forecast_data and self.is_nwac_stevens_pass_forecast(forecast_data):
                forecast_data['api_id'] = test_id
                found_forecasts.append(forecast_data)
                self.forecasts_found += 1
                logger.info(f"Found Stevens Pass forecast: ID {test_id}, Date: {forecast_data.get('published_time', 'Unknown')}")
        
        return found_forecasts
    
    def gap_based_scan(self, start_id: int, end_id: int) -> List[Dict]:
        """Use gap-based prediction to find Stevens Pass forecasts"""
        self.start_time = time.time()
        self.requests_made = 0
        self.forecasts_found = 0
        
        all_forecasts = []
        found_ids: Set[int] = set()
        
        logger.info(f"Starting gap-based scan from {start_id} to {end_id}")
        logger.info(f"Using average gap of {self.average_gap} with ±{self.gap_tolerance} tolerance")
        
        # Phase 1: Predictive sampling - jump by average gap
        current_id = start_id
        consecutive_misses = 0
        max_consecutive_misses = 5  # Increased from 3 to handle gaps better
        
        while current_id <= end_id and consecutive_misses < max_consecutive_misses:
            # Search in local range around predicted ID
            local_forecasts = self.search_local_range(current_id, self.gap_tolerance)
            
            if local_forecasts:
                for forecast in local_forecasts:
                    forecast_id = forecast['api_id']
                    if forecast_id not in found_ids:
                        all_forecasts.append(forecast)
                        found_ids.add(forecast_id)
                
                consecutive_misses = 0
                # Use the highest found ID as next anchor point
                last_found_id = max(f['api_id'] for f in local_forecasts)
                current_id = last_found_id + self.average_gap
            else:
                consecutive_misses += 1
                current_id += self.average_gap
                logger.debug(f"No forecasts found around {current_id}, consecutive misses: {consecutive_misses}")
        
        # Phase 1.5: If we stopped early due to misses, try larger jumps to cover full range
        if current_id < end_id:
            logger.info(f"Phase 1.5: Extending search from {current_id} to {end_id} with larger jumps")
            large_jump = self.average_gap * 2  # Double the jump size
            current_id = max(current_id, start_id + large_jump)
            
            while current_id <= end_id:
                local_forecasts = self.search_local_range(current_id, self.gap_tolerance)
                
                if local_forecasts:
                    for forecast in local_forecasts:
                        forecast_id = forecast['api_id']
                        if forecast_id not in found_ids:
                            all_forecasts.append(forecast)
                            found_ids.add(forecast_id)
                
                current_id += large_jump
        
        # Phase 2: Fill gaps using smaller increments
        logger.info("Phase 2: Gap-filling with finer search...")
        
        if all_forecasts:
            # Sort by ID to find gaps
            all_forecasts.sort(key=lambda x: x['api_id'])
            
            for i in range(len(all_forecasts) - 1):
                current_forecast_id = all_forecasts[i]['api_id']
                next_forecast_id = all_forecasts[i + 1]['api_id']
                gap = next_forecast_id - current_forecast_id
                
                # If gap is larger than expected, search in between
                if gap > self.max_gap:
                    logger.info(f"Large gap detected: {current_forecast_id} → {next_forecast_id} (gap: {gap})")
                    
                    # Search middle points
                    search_points = [
                        current_forecast_id + gap // 3,
                        current_forecast_id + 2 * gap // 3
                    ]
                    
                    for search_id in search_points:
                        local_forecasts = self.search_local_range(search_id, 15)
                        for forecast in local_forecasts:
                            forecast_id = forecast['api_id']
                            if forecast_id not in found_ids:
                                all_forecasts.append(forecast)
                                found_ids.add(forecast_id)
        
        # Final sort
        all_forecasts.sort(key=lambda x: x['api_id'])
        
        elapsed_time = time.time() - self.start_time
        logger.info(f"Gap-based scan complete!")
        logger.info(f"Found {len(all_forecasts)} Stevens Pass forecasts")
        logger.info(f"Made {self.requests_made} API requests in {elapsed_time:.1f} seconds")
        logger.info(f"Average: {elapsed_time/self.requests_made:.3f} seconds per request")
        
        # Calculate efficiency vs sequential approach
        total_range = end_id - start_id + 1
        efficiency = (total_range / self.requests_made) if self.requests_made > 0 else 0
        logger.info(f"Efficiency: {efficiency:.1f}x faster than sequential scanning")
        
        return all_forecasts
    
    def extract_date_id_pairs(self, forecasts: List[Dict]) -> List[Tuple[datetime.date, int]]:
        """Extract (date, id) pairs from forecasts, sorted by date"""
        date_id_pairs = []
        for forecast in forecasts:
            published_time = forecast.get('published_time', '')
            if published_time:
                try:
                    dt = datetime.fromisoformat(published_time.replace('Z', '+00:00')).replace(tzinfo=None)
                    date_id_pairs.append((dt.date(), forecast['api_id']))
                except (ValueError, AttributeError):
                    continue
        
        return sorted(date_id_pairs)
    
    def find_missing_dates(self, date_id_pairs: List[Tuple[datetime.date, int]], 
                          start_date: str, end_date: str) -> List[datetime.date]:
        """Find missing weekday dates in the forecast timeline"""
        if not date_id_pairs:
            return []
        
        # Convert string dates to date objects
        target_start = datetime.strptime(start_date, '%Y-%m-%d').date()
        target_end = datetime.strptime(end_date, '%Y-%m-%d').date()
        
        # Use actual data range if it's within target range
        actual_start = date_id_pairs[0][0]
        actual_end = date_id_pairs[-1][0]
        
        search_start = max(target_start, actual_start)
        search_end = min(target_end, actual_end)
        
        # Get dates we already have
        found_dates = set(date for date, _ in date_id_pairs)
        
        # Find missing weekday dates
        missing_dates = []
        current = search_start
        while current <= search_end:
            if current not in found_dates and current.weekday() < 5:  # Monday=0, Friday=4
                missing_dates.append(current)
            current += timedelta(days=1)
        
        logger.info(f"Found {len(missing_dates)} missing weekday dates between {search_start} and {search_end}")
        return missing_dates
    
    def get_id_range_for_date(self, target_date: datetime.date, 
                             date_id_pairs: List[Tuple[datetime.date, int]]) -> Tuple[int, int]:
        """Get ID range to search for a missing date based on surrounding dates"""
        # Find dates before and after target date
        before_date = before_id = None
        after_date = after_id = None
        
        for date, id in date_id_pairs:
            if date < target_date:
                before_date, before_id = date, id
            elif date > target_date and after_date is None:
                after_date, after_id = date, id
                break
        
        # Calculate search range
        if before_id and after_id:
            # Search between the two IDs
            start_id = before_id + 1
            end_id = after_id - 1
        elif before_id:
            # Only have before, estimate forward
            days_forward = (target_date - before_date).days
            estimated_gap = days_forward * self.average_gap
            start_id = before_id + 1
            end_id = before_id + estimated_gap + 50  # Add buffer
        elif after_id:
            # Only have after, estimate backward
            days_backward = (after_date - target_date).days
            estimated_gap = days_backward * self.average_gap
            start_id = after_id - estimated_gap - 50  # Add buffer
            end_id = after_id - 1
        else:
            # No reference points, use default range
            start_id = 155000
            end_id = 167000
        
        return max(1, start_id), max(start_id, end_id)
    
    def search_id_range_for_date(self, target_date: datetime.date, start_id: int, end_id: int) -> List[Dict]:
        """Search a specific ID range for forecasts matching target date"""
        found_forecasts = []
        target_date_str = target_date.strftime('%Y-%m-%d')
        
        logger.info(f"Searching IDs {start_id}-{end_id} for date {target_date}")
        
        # Use binary search approach for efficiency
        search_ids = []
        
        # If range is small, search all
        if end_id - start_id <= 100:
            search_ids = list(range(start_id, end_id + 1))
        else:
            # Sample key points in the range
            mid = (start_id + end_id) // 2
            quarter = (start_id + mid) // 2
            three_quarter = (mid + end_id) // 2
            
            search_ids = [start_id, quarter, mid, three_quarter, end_id]
            
            # Add more points if initial search is successful
            additional_points = []
            for i in range(1, len(search_ids)):
                gap = search_ids[i] - search_ids[i-1]
                if gap > 20:
                    additional_points.extend(range(search_ids[i-1] + 10, search_ids[i], 10))
            
            search_ids.extend(additional_points)
            search_ids = sorted(set(search_ids))
        
        for forecast_id in search_ids:
            forecast_data = self.fetch_forecast(forecast_id)
            
            if forecast_data and self.is_nwac_stevens_pass_forecast(forecast_data):
                published_time = forecast_data.get('published_time', '')
                if published_time:
                    try:
                        dt = datetime.fromisoformat(published_time.replace('Z', '+00:00')).replace(tzinfo=None)
                        forecast_date = dt.date()
                        
                        if forecast_date == target_date:
                            forecast_data['api_id'] = forecast_id
                            found_forecasts.append(forecast_data)
                            logger.info(f"Found missing date {target_date}: ID {forecast_id}")
                        
                    except (ValueError, AttributeError):
                        continue
        
        return found_forecasts
    
    def fill_missing_dates(self, initial_forecasts: List[Dict], start_date: str, end_date: str) -> List[Dict]:
        """Fill in missing dates using targeted ID range searches"""
        logger.info("Phase 3: Date-driven gap filling...")
        
        # Extract date-ID pairs from initial results
        date_id_pairs = self.extract_date_id_pairs(initial_forecasts)
        if not date_id_pairs:
            logger.warning("No valid date-ID pairs found in initial forecasts")
            return initial_forecasts
        
        logger.info(f"Initial forecasts cover {date_id_pairs[0][0]} to {date_id_pairs[-1][0]}")
        
        # Find missing dates
        missing_dates = self.find_missing_dates(date_id_pairs, start_date, end_date)
        
        if not missing_dates:
            logger.info("No missing dates found!")
            return initial_forecasts
        
        # Search for each missing date
        all_forecasts = initial_forecasts.copy()
        found_ids = set(f['api_id'] for f in initial_forecasts)
        
        initial_request_count = self.requests_made
        
        for i, missing_date in enumerate(missing_dates):
            if i % 10 == 0:
                logger.info(f"Searching for missing dates: {i+1}/{len(missing_dates)}")
            
            # Get ID range to search
            start_id, end_id = self.get_id_range_for_date(missing_date, date_id_pairs)
            
            # Search for forecasts in that range
            found_forecasts = self.search_id_range_for_date(missing_date, start_id, end_id)
            
            # Add any new forecasts
            for forecast in found_forecasts:
                forecast_id = forecast['api_id']
                if forecast_id not in found_ids:
                    all_forecasts.append(forecast)
                    found_ids.add(forecast_id)
                    
                    # Update date_id_pairs for future searches
                    forecast_date = datetime.fromisoformat(
                        forecast['published_time'].replace('Z', '+00:00')
                    ).replace(tzinfo=None).date()
                    date_id_pairs.append((forecast_date, forecast_id))
                    date_id_pairs.sort()
        
        gap_fill_requests = self.requests_made - initial_request_count
        logger.info(f"Gap filling added {len(all_forecasts) - len(initial_forecasts)} forecasts")
        logger.info(f"Gap filling used {gap_fill_requests} additional requests")
        
        return all_forecasts
    
    def filter_by_date_range(self, forecasts: List[Dict], start_date: str, end_date: str) -> List[Dict]:
        """Filter forecasts by date range"""
        start_dt = datetime.strptime(start_date, '%Y-%m-%d')
        end_dt = datetime.strptime(end_date, '%Y-%m-%d')
        
        filtered = []
        for forecast in forecasts:
            published_time = forecast.get('published_time')
            if published_time:
                try:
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
                
                # Clean up bottom_line
                bottom_line = forecast.get('bottom_line', '')
                if bottom_line:
                    import re
                    bottom_line = re.sub(r'<[^>]+>', '', bottom_line)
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
    """Test the gap-based scraper with Stevens Pass data"""
    scraper = NWACGapBasedScraper(rate_limit_seconds=0.05)
    
    logger.info("Testing NWAC Gap-Based Scraper for Stevens Pass forecasts...")
    logger.info("="*60)
    
    # Use the same range as before: Stevens Pass 155542 to 166670
    start_id = 155542
    end_id = 166670
    
    logger.info(f"Scanning range {start_id} to {end_id} ({end_id - start_id + 1:,} total IDs)")
    
    # Phase 1: Gap-based scan
    initial_forecasts = scraper.gap_based_scan(start_id, end_id)
    
    if initial_forecasts:
        logger.info(f"Phase 1 complete: {len(initial_forecasts)} forecasts found")
        
        # Phase 2: Fill missing dates
        complete_forecasts = scraper.fill_missing_dates(
            initial_forecasts,
            start_date='2024-09-01', 
            end_date='2025-08-31'
        )
        
        # Filter by date range (Sept 1, 2024 to Aug 31, 2025)
        filtered_forecasts = scraper.filter_by_date_range(
            complete_forecasts, 
            start_date='2024-09-01', 
            end_date='2025-08-31'
        )
        
        # Show sample data
        if filtered_forecasts:
            logger.info(f"Sample forecast data:")
            sample = filtered_forecasts[0]
            logger.info(f"ID: {sample.get('api_id')}")
            logger.info(f"Published: {sample.get('published_time')}")
            logger.info(f"Author: {sample.get('author')}")
            logger.info(f"Zones: {[z.get('name') for z in sample.get('forecast_zone', [])]}")
            
            # Show ID distribution
            ids = sorted([f['api_id'] for f in filtered_forecasts])
            logger.info(f"ID range: {ids[0]} to {ids[-1]}")
            if len(ids) > 1:
                gaps = [ids[i+1] - ids[i] for i in range(len(ids)-1)]
                avg_gap = sum(gaps) / len(gaps)
                logger.info(f"Average gap between forecasts: {avg_gap:.1f}")
                logger.info(f"Gap range: {min(gaps)} to {max(gaps)}")
        
        # Save data
        scraper.save_to_json(filtered_forecasts, "stevens_pass_complete.json")
        scraper.save_to_csv(filtered_forecasts, "stevens_pass_complete.csv")
        
        return filtered_forecasts
    else:
        logger.warning("No Stevens Pass forecasts found")
        return []

if __name__ == "__main__":
    main()