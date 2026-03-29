"""WFMU Music Assistant Provider.

Provides:
- Live streams: WFMU Freeform, Rock'n'Soul Radio, Give the Drummer Radio, Sheena's Jungle Room
- Full show archive: browse every show by year, every episode ever archived
- Search: across show names and recent episode titles
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from typing import TYPE_CHECKING, AsyncGenerator, Sequence
from urllib.parse import parse_qs, urlencode, urlparse

import aiohttp

from music_assistant_models.enums import ContentType, MediaType, ProviderFeature, StreamType
from music_assistant_models.media_items import (
    AudioFormat,
    BrowseFolder,
    ProviderMapping,
    Radio,
    Track,
    UniqueList,
)
from music_assistant_models.streamdetails import StreamDetails

from music_assistant.models.music_provider import MusicProvider

if TYPE_CHECKING:
    from music_assistant_models.config_entries import ConfigEntry, ProviderConfig
    from music_assistant_models.provider import ProviderManifest
    from music_assistant.mass import MusicAssistant
    from music_assistant.models import ProviderInstanceType

WFMU_BASE = "https://www.wfmu.org"
ARCHIVE_FEED_ALL = f"{WFMU_BASE}/archivefeed/mp3.xml"
ARCHIVE_FEED_SHOW = f"{WFMU_BASE}/archivefeed/mp3/{{code}}.xml"
PLAYLISTS_URL = f"{WFMU_BASE}/playlists/"
PLAYLIST_SHOW_URL = f"{WFMU_BASE}/playlists/{{code}}"
PLAYLIST_YEAR_URL = f"{WFMU_BASE}/playlists/{{code}}{{year}}"
LISTEN_M3U_URL = f"{WFMU_BASE}/listen.m3u"

LIVE_STREAMS = [
    {
        "id": "freeform",
        "name": "WFMU Freeform",
        "url": "http://stream0.wfmu.org/freeform-128k.mp3",
    },
    {
        "id": "rocknsoul",
        "name": "Rock'n'Soul Radio",
        "url": "http://stream0.wfmu.org/rocknsoul",
    },
    {
        "id": "drummer",
        "name": "Give the Drummer Radio",
        "url": "http://stream0.wfmu.org/drummer",
    },
    {
        "id": "sheena",
        "name": "Sheena's Jungle Room",
        "url": "http://stream0.wfmu.org/sheena",
    },
]

# Matches an episode <li>:  December 31, 2024: <b>Title</b> ... show=NNN&archive=NNN
# Groups: date, title, show_id, archive_id
_EPISODE_RE = re.compile(
    r"(\w+ \d{1,2},\s*\d{4})\s*:.*?<b>([^<]{1,120})</b>.*?"
    r"flashplayer\.php\?version=3&(?:amp;)?show=(\d+)&(?:amp;)?archive=(\d+)",
    re.DOTALL,
)

# Year links on a show page: /playlists/WA2017
_YEAR_LINK_RE = re.compile(r'/playlists/([A-Za-z0-9]{1,4})(\d{4})')

SUPPORTED_FEATURES = {
    ProviderFeature.BROWSE,
    ProviderFeature.LIBRARY_RADIOS,
}


async def setup(
    mass: MusicAssistant,
    manifest: ProviderManifest,
    config: ProviderConfig,
) -> ProviderInstanceType:
    """Set up the WFMU provider."""
    return WFMUProvider(mass, manifest, config)


async def get_config_entries(
    mass: MusicAssistant,
    instance_id: str | None = None,
    action: str | None = None,
    values: dict | None = None,
) -> tuple[ConfigEntry, ...]:
    """No configuration required."""
    return ()


class WFMUProvider(MusicProvider):
    """Music Assistant provider for WFMU radio."""

    _session: aiohttp.ClientSession | None = None
    _show_list: list[dict] | None = None          # [{code, name}, ...]
    _show_years: dict[str, list[str]] | None = None  # code → [year, ...]

    @property
    def supported_features(self) -> set[ProviderFeature]:
        return SUPPORTED_FEATURES

    @property
    def is_streaming_provider(self) -> bool:
        return True

    async def loaded_in_mass(self) -> None:
        self._session = aiohttp.ClientSession(
            headers={"User-Agent": "MusicAssistant/WFMU-Provider/1.0"}
        )
        self._show_years = {}

    async def unload(self, is_removed: bool = False) -> None:
        if self._session:
            await self._session.close()
            self._session = None

    # ------------------------------------------------------------------
    # Library
    # ------------------------------------------------------------------

    async def get_library_radios(self) -> AsyncGenerator[Radio, None]:
        for stream in LIVE_STREAMS:
            yield self._make_radio(stream)

    async def get_radio(self, prov_radio_id: str) -> Radio:
        # item_id is stored as "live:{id}" but MA may pass either form
        live_id = prov_radio_id.removeprefix("live:")
        for stream in LIVE_STREAMS:
            if stream["id"] == live_id:
                return self._make_radio(stream)
        raise KeyError(f"Unknown radio id: {prov_radio_id}")

    # ------------------------------------------------------------------
    # Browse
    # ------------------------------------------------------------------

    async def browse(self, path: str) -> Sequence[BrowseFolder | Radio | Track]:
        """Browse WFMU content.

        Paths:
          {id}://                       → root (Live / Recent / Archive by Show)
          {id}://live                   → live stream Radio items
          {id}://recent                 → latest episodes across all shows (RSS)
          {id}://archive                → all shows as folders
          {id}://archive/{CODE}         → year folders for that show + recent folder
          {id}://archive/{CODE}/recent  → most recent episodes via RSS
          {id}://archive/{CODE}/{YEAR}  → all episodes for that year
        """
        suffix = path.removeprefix(f"{self.instance_id}://").rstrip("/")

        if suffix in ("", self.instance_id):
            return self._root_folders()

        if suffix == "live":
            return [self._make_radio(s) for s in LIVE_STREAMS]

        if suffix == "recent":
            return await self._fetch_recent_rss()

        if suffix == "archive":
            return await self._show_folders()

        parts = suffix.split("/")
        if parts[0] == "archive" and len(parts) == 2:
            code = parts[1].upper()
            return await self._show_year_folders(code)

        if parts[0] == "archive" and len(parts) == 3:
            code = parts[1].upper()
            year_or_recent = parts[2]
            if year_or_recent == "recent":
                return await self._fetch_show_rss(code)
            return await self._fetch_year_episodes(code, year_or_recent)

        return []

    def _root_folders(self) -> list[BrowseFolder]:
        return [
            BrowseFolder(
                item_id="live",
                provider=self.instance_id,
                path=f"{self.instance_id}://live",
                name="Live Streams",
            ),
            BrowseFolder(
                item_id="recent",
                provider=self.instance_id,
                path=f"{self.instance_id}://recent",
                name="Recent Episodes",
            ),
            BrowseFolder(
                item_id="archive",
                provider=self.instance_id,
                path=f"{self.instance_id}://archive",
                name="Archive by Show",
            ),
        ]

    async def _show_folders(self) -> list[BrowseFolder]:
        shows = await self._get_show_list()
        return [
            BrowseFolder(
                item_id=f"archive/{show['code']}",
                provider=self.instance_id,
                path=f"{self.instance_id}://archive/{show['code']}",
                name=show["name"],
            )
            for show in shows
        ]

    async def _show_year_folders(self, code: str) -> list[BrowseFolder]:
        """Return year folders for a show, newest first, plus a Recent folder."""
        years = await self._get_show_years(code)
        folders: list[BrowseFolder] = [
            BrowseFolder(
                item_id=f"archive/{code}/recent",
                provider=self.instance_id,
                path=f"{self.instance_id}://archive/{code}/recent",
                name="Recent (RSS)",
            )
        ]
        for year in sorted(years, reverse=True):
            folders.append(
                BrowseFolder(
                    item_id=f"archive/{code}/{year}",
                    provider=self.instance_id,
                    path=f"{self.instance_id}://archive/{code}/{year}",
                    name=year,
                )
            )
        return folders

    # ------------------------------------------------------------------
    # Stream details
    # ------------------------------------------------------------------

    async def get_stream_details(
        self, item_id: str, media_type: MediaType = MediaType.UNKNOWN
    ) -> StreamDetails:
        if item_id.startswith("live:"):
            live_id = item_id.removeprefix("live:")
            for stream in LIVE_STREAMS:
                if stream["id"] == live_id:
                    return StreamDetails(
                        provider=self.instance_id,
                        item_id=item_id,
                        audio_format=AudioFormat(content_type=ContentType.UNKNOWN),
                        media_type=MediaType.RADIO,
                        path=stream["url"],
                        stream_type=StreamType.HTTP,
                        allow_seek=False,
                        can_seek=False,
                    )
            raise KeyError(f"Unknown live stream: {live_id}")

        if item_id.startswith("archive:"):
            # Format: "archive:{archive_id}:{show_id}" (show_id may be empty)
            parts = item_id.removeprefix("archive:").split(":", 1)
            archive_id = parts[0]
            show_id = parts[1] if len(parts) > 1 else ""
            mp3_url = await self._resolve_archive_url(archive_id, show_id)
            return StreamDetails(
                provider=self.instance_id,
                item_id=item_id,
                audio_format=AudioFormat(content_type=ContentType.MP3),
                media_type=MediaType.TRACK,
                path=mp3_url,
                stream_type=StreamType.HTTP,
                allow_seek=True,
                can_seek=True,
            )

        raise KeyError(f"Unknown item_id format: {item_id}")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _make_radio(self, stream: dict) -> Radio:
        radio = Radio(
            item_id=f"live:{stream['id']}",
            provider=self.instance_id,
            name=stream["name"],
        )
        radio.provider_mappings = UniqueList(
            [
                ProviderMapping(
                    item_id=f"live:{stream['id']}",
                    provider_domain=self.domain,
                    provider_instance=self.instance_id,
                )
            ]
        )
        return radio

    def _make_track(self, archive_id: str, show_id: str, title: str) -> Track:
        """Create a Track. item_id format: archive:{archive_id}:{show_id}"""
        item_id = f"archive:{archive_id}:{show_id}"
        track = Track(
            item_id=item_id,
            provider=self.instance_id,
            name=title,
        )
        track.provider_mappings = UniqueList(
            [
                ProviderMapping(
                    item_id=item_id,
                    provider_domain=self.domain,
                    provider_instance=self.instance_id,
                )
            ]
        )
        return track

    async def _get(self, url: str) -> str | None:
        """Fetch a URL and return text, or None on error."""
        try:
            async with self._session.get(url, timeout=aiohttp.ClientTimeout(total=15)) as resp:
                if resp.status == 200:
                    return await resp.text()
        except Exception as exc:
            self.logger.warning("GET %s failed: %s", url, exc)
        return None

    async def _get_show_list(self) -> list[dict]:
        """Return cached list of {code, name} scraped from wfmu.org/playlists/.

        Each show entry on the page looks like:
          <span ... id="KDBprogram-WA"> ... </span>
          <b>Wake</b> with Clay Pigeon
          - <a href="/playlists/WA">playlists and archives</a>
        """
        if self._show_list is not None:
            return self._show_list

        shows = []
        html = await self._get(PLAYLISTS_URL)
        if html:
            seen: set[str] = set()
            for chunk in html.split('id="KDBprogram-')[1:]:
                code_match = re.match(r'([A-Za-z0-9]{1,4})"', chunk)
                if not code_match:
                    continue
                code = code_match.group(1).upper()
                if code in seen:
                    continue
                # Name = <b>bold part</b> + any trailing plain text before a dash/bracket
                name_match = re.search(r'<b>([^<]+)</b>\s*([^<\[\-\(]*)', chunk[:500])
                if not name_match:
                    continue
                bold = name_match.group(1).strip()
                rest = name_match.group(2).strip()
                name = f"{bold} {rest}".strip() if rest else bold
                if name:
                    seen.add(code)
                    shows.append({"code": code, "name": name})
            shows.sort(key=lambda s: s["name"])

        self._show_list = shows
        return shows

    async def _get_show_years(self, code: str) -> list[str]:
        """Return list of years available for a show, scraped from its playlist page."""
        if code in self._show_years:
            return self._show_years[code]

        years: list[str] = []
        url = PLAYLIST_SHOW_URL.format(code=code)
        html = await self._get(url)
        if html:
            for match_code, year in _YEAR_LINK_RE.findall(html):
                if match_code.upper() == code:
                    years.append(year)
            # Check if the base page itself has episodes and infer the current year
            episodes = self._parse_episodes_from_html(html, code)
            if episodes:
                first_title = episodes[0].name
                year_match = re.search(r'\b(20\d{2})\b', first_title)
                if year_match and year_match.group(1) not in years:
                    years.append(year_match.group(1))

        self._show_years[code] = sorted(set(years))
        return self._show_years[code]

    async def _fetch_year_episodes(self, code: str, year: str) -> list[Track]:
        """Scrape all episodes for a show in a given year."""
        url = PLAYLIST_YEAR_URL.format(code=code, year=year)
        html = await self._get(url)
        if not html:
            return []
        return self._parse_episodes_from_html(html, code)

    def _parse_episodes_from_html(self, html: str, show_code: str) -> list[Track]:
        """Extract episodes from a WFMU playlist page.

        Each <li> looks like:
          December 31, 2024: <b>Title</b> ...
          <a href="/flashplayer.php?version=3&show=NNN&archive=NNN">Listen</a>
        """
        tracks: list[Track] = []
        for li_chunk in re.split(r'<li[^>]*>', html)[1:]:
            match = _EPISODE_RE.search(li_chunk)
            if match:
                date_str, ep_title, show_id, archive_id = match.groups()
                ep_title = ep_title.strip()
                date_str = date_str.strip().rstrip(":")
                display = f"{ep_title} — {date_str}" if ep_title else date_str
                tracks.append(self._make_track(archive_id, show_id, display))
        return tracks

    async def _fetch_recent_rss(self) -> list[Track]:
        """Recent episodes across all shows via global RSS feed."""
        return await self._parse_rss_feed(ARCHIVE_FEED_ALL)

    async def _fetch_show_rss(self, code: str) -> list[Track]:
        """Most recent episodes for a show via its RSS feed."""
        return await self._parse_rss_feed(ARCHIVE_FEED_SHOW.format(code=code.upper()))

    async def _parse_rss_feed(self, feed_url: str) -> list[Track]:
        """Parse a WFMU archive RSS feed into Track objects."""
        tracks: list[Track] = []
        html = await self._get(feed_url)
        if not html:
            return tracks
        try:
            root = ET.fromstring(html)
            channel = root.find("channel")
            if channel is None:
                return tracks
            for item in channel.findall("item"):
                title_el = item.find("title")
                link_el = item.find("link")
                if title_el is None or link_el is None:
                    continue
                title = re.sub(
                    r"^WFMU\s+MP3\s+Archive:\s*", "",
                    (title_el.text or "").strip(),
                    flags=re.IGNORECASE,
                )
                link = (link_el.text or "").strip()
                archive_id, show_id = self._extract_ids(link)
                if archive_id:
                    tracks.append(self._make_track(archive_id, show_id or "", title))
        except Exception as exc:
            self.logger.warning("Failed to parse RSS feed %s: %s", feed_url, exc)
        return tracks

    def _extract_ids(self, url: str) -> tuple[str | None, str | None]:
        """Extract (archive_id, show_id) from a WFMU listen.m3u or flashplayer URL."""
        try:
            params = parse_qs(urlparse(url).query)
            archive_ids = params.get("archive")
            show_ids = params.get("show")
            return (
                archive_ids[0] if archive_ids else None,
                show_ids[0] if show_ids else None,
            )
        except Exception:
            pass
        return None, None

    def _extract_archive_id(self, url: str) -> str | None:
        """Extract only archive= parameter. Kept for backwards compatibility."""
        archive_id, _ = self._extract_ids(url)
        return archive_id

    async def _resolve_archive_url(self, archive_id: str, show_id: str = "") -> str:
        """Follow WFMU's M3U to get the direct mp3archives.wfmu.org URL.

        The listen.m3u endpoint requires both archive= and show= parameters.
        """
        params: dict[str, str] = {"archive": archive_id}
        if show_id:
            params["show"] = show_id
        m3u_url = f"{LISTEN_M3U_URL}?{urlencode(params)}"
        content = await self._get(m3u_url)
        if content:
            for line in content.splitlines():
                line = line.strip()
                if line.startswith("http"):
                    return line
        return m3u_url  # fall back to the M3U URL itself
