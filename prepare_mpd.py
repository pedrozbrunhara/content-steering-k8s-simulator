#!/usr/bin/env python3
"""Insere BaseURL (3 CDNs) e ContentSteering no MPD do bucket."""
import re, sys
from pathlib import Path

mpd_path = Path(sys.argv[1])                       # ex.: bucket/Eldorado/4sec/avc/manifest.mpd
content_dir = sys.argv[2].strip("/")               # ex.: Eldorado/4sec/avc
text = mpd_path.read_text(encoding="utf-8")

if "serviceLocation" in text or "<ContentSteering" in text:
    sys.exit("MPD já foi preparado.")

base_urls = "".join(
    f'\n\t<BaseURL serviceLocation="cdn-{i}">'
    f"https://cdn-{i}.default.svc.cluster.local/{content_dir}/</BaseURL>"
    for i in (1, 2, 3)
)
steering = (
    '\n\t<ContentSteering queryBeforeStart="true" defaultServiceLocation="cdn-1">'
    "http://steering-server.default.svc.cluster.local:30500/manifest.json</ContentSteering>"
)

# BaseURL: depois de </ProgramInformation> (ou logo após <MPD ...>) e antes de ServiceDescription/Period
if "</ProgramInformation>" in text:
    text = text.replace("</ProgramInformation>", "</ProgramInformation>" + base_urls, 1)
else:
    text = re.sub(r"(<MPD\b[^>]*>)", lambda m: m.group(1) + base_urls, text, count=1)
# ContentSteering: depois de </Period> (último Period)
idx = text.rindex("</Period>") + len("</Period>")
text = text[:idx] + steering + text[idx:]

mpd_path.write_text(text, encoding="utf-8")
print("OK:", mpd_path)
