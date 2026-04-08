import datetime
from typing import Dict, Any, Optional

import requests

def fetch_external_context(timezone: str = "Africa/Cairo", timeout_s: float = 6.0) -> Dict[str, Any]:
    """Fetch small external context from a public API (no key). Falls back safely if offline.

    Source: WorldTimeAPI
    """
    url = f"https://worldtimeapi.org/api/timezone/{timezone}"
    try:
        r = requests.get(url, timeout=timeout_s)
        r.raise_for_status()
        data = r.json()
        return {
            "source": "worldtimeapi.org",
            "timezone": data.get("timezone", timezone),
            "datetime": data.get("datetime"),
            "utc_offset": data.get("utc_offset"),
            "day_of_week": data.get("day_of_week"),
            "week_number": data.get("week_number"),
        }
    except Exception as e:
        # Offline / blocked / rate-limited
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        return {
            "source": "fallback_local_time",
            "timezone": timezone,
            "datetime": now,
            "note": f"External API unavailable: {type(e).__name__}"
        }
