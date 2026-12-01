"""Create draft-first releases; compare native SHA-256 on every existing asset. Never clobber."""

import json
import os
import re
import shutil
import subprocess
import time

import httpx

from .core import asset, canonical
from .vertex import retry_time


def safe(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value):
        raise ValueError("invalid release tag/filename")
    return value


def verify(store, descriptor):
    actual = store.assets(descriptor["tag"]).get(descriptor["name"])
    if descriptor != actual:
        raise ValueError(
            f"missing or conflicting asset: {descriptor['tag']}/{descriptor['name']}"
        )


def json_file(out, name, data):
    out.mkdir(parents=True, exist_ok=True)
    file = out / safe(name)
    file.write_text(canonical(data) + "\n", encoding="utf-8")
    return file


def read_json(store, tag, name, out):
    descriptor = store.assets(tag).get(name)
    if not descriptor:
        raise ValueError(f"missing required asset {tag}/{name}")
    return json.loads(store.get(descriptor, out).read_text())


class LocalStore:
    """Offline release directory used for local censuses and integration verification."""

    def __init__(self, root):
        self.root = root

    def assets(self, tag):
        return {
            f.name: asset(tag, f)
            for f in (self.root / safe(tag)).glob("*")
            if not f.name.startswith(".")
        }

    def require_clean(self, tag):
        return

    def put(self, tag, path, exclusive=False):
        descriptor = asset(tag, path)
        dest = self.root / safe(tag) / safe(path.name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            if exclusive:
                raise ValueError("reservation collision")
            verify(self, descriptor)
        else:
            if (dest.parent / ".sealed").exists():
                raise ValueError("release already sealed")
            with dest.open("xb") as stream, path.open("rb") as src:
                shutil.copyfileobj(src, stream)
        return descriptor

    def get(self, descriptor, out):
        verify(self, descriptor)
        out.mkdir(parents=True, exist_ok=True)
        dest = out / safe(descriptor["name"])
        shutil.copyfile(self.root / safe(descriptor["tag"]) / dest.name, dest)
        return dest

    def verify_receipt(self, tag, data, out):
        if not self.sealed(tag):
            raise ValueError("incomplete Map release")
        verify(self, asset(tag, json_file(out, "manifest.json", data)))

    def seal(self, tag):
        (self.root / safe(tag) / ".sealed").touch()

    def sealed(self, tag):
        return (self.root / safe(tag) / ".sealed").is_file()


class GitHubStore:
    def __init__(self):
        self.repo = os.environ["GITHUB_REPOSITORY"]
        self.target = os.environ["GITHUB_SHA"]
        self.cache = {}
        self.releases = {}
        self.starters = {}
        self.immutable = set()
        deadline = os.getenv("CORPUS_MAP_DEADLINE")
        self.upload_deadline = time.monotonic() + (
            int(deadline) - time.time() - 15 if deadline else 40 * 60
        )
        self.next_write = 0.0

    def gh(self, *args, check=False):
        return subprocess.run(
            ["gh", *args], capture_output=True, text=True, check=check
        )

    def info(self, tag):
        safe(tag)
        if tag not in self.releases:
            # gh release view resolves both unpublished draft releases and published tags.
            r = self.gh(
                "release",
                "view",
                tag,
                "-R",
                self.repo,
                "--json",
                "apiUrl,isDraft,isImmutable,uploadUrl",
            )
            if r.returncode:
                if (
                    "release not found" in r.stderr.lower()
                    or "http 404" in r.stderr.lower()
                ):
                    return None
                raise RuntimeError("GitHub release lookup failed: " + r.stderr.strip())
            self.releases[tag] = json.loads(r.stdout)
        return self.releases[tag]

    def assets(self, tag):
        info = self.info(tag)
        if not info:
            return {}
        if tag not in self.cache:
            url = info["apiUrl"] + "/assets?per_page=100"
            resp = self.gh("api", "--paginate", url, "--jq", ".[] | @json", check=True)
            result = {}
            self.starters[tag] = {}
            for line in resp.stdout.splitlines():
                x = json.loads(line)
                if (
                    info["isDraft"]
                    and x["state"] == "starter"
                    and x["size"] == 0
                    and not x.get("digest")
                ):
                    self.starters[tag][safe(x["name"])] = x["id"]
                    continue
                if x["state"] != "uploaded" or not re.fullmatch(
                    r"sha256:[0-9a-f]{64}", x.get("digest") or ""
                ):
                    raise ValueError("asset upload incomplete or SHA-256 unavailable")
                result[x["name"]] = {
                    "tag": tag,
                    "name": x["name"],
                    "bytes": x["size"],
                    "sha256": x["digest"][7:],
                }
            self.cache[tag] = result
        return self.cache[tag]

    def require_clean(self, tag):
        self.assets(tag)
        if missing := self.starters.get(tag):
            raise ValueError(
                f"draft {tag} has incomplete uploads {missing}; run repair-upload with the exact asset ID"
            )

    def remove_starter(self, tag, name, asset_id):
        self.cache.pop(tag, None)
        info = self.info(tag)
        self.assets(tag)
        if (
            not info
            or not info["isDraft"]
            or self.starters.get(tag, {}).get(name) != asset_id
            or type(asset_id) is not int
            or asset_id < 1
        ):
            raise ValueError("starter asset ID, state, or release does not match")
        # Serialized workflow repair, after fresh inventory. Never DELETE an uploaded asset.
        self.gh(
            "api",
            "-X",
            "DELETE",
            f"repos/{self.repo}/releases/assets/{asset_id}",
            check=True,
        )
        self.cache.pop(tag, None)

    def put(self, tag, path, exclusive=False):
        descriptor = asset(safe(tag), path)
        safe(path.name)
        if not self.info(tag):
            self.gh(
                "release",
                "create",
                tag,
                "-R",
                self.repo,
                "--target",
                self.target,
                "--draft",
                "--prerelease",
                "--title",
                tag,
                "--notes",
                "JuDDGES corpus data",
                check=True,
            )
        current = self.assets(tag)
        if path.name in self.starters.get(tag, {}):
            raise ValueError(f"incomplete draft payload {path.name}; run repair-upload")
        if path.name in current:
            if exclusive:
                raise ValueError("reservation collision")
            verify(self, descriptor)
            return descriptor
        if not self.info(tag)["isDraft"]:
            raise ValueError("cannot append to published release")
        release_id = self.info(tag)["apiUrl"].rsplit("/", 1)[-1]
        if not release_id.isdecimal():
            raise ValueError("invalid release ID")
        token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
        if not token:
            raise ValueError("GH_TOKEN required to publish corpus assets")
        url = self.info(tag)["uploadUrl"].split("{", 1)[0]
        if (
            url
            != f"https://uploads.github.com/repos/{self.repo}/releases/{release_id}/assets"
        ):
            raise ValueError("unrecognized GitHub release upload URL")
        for attempt in range(5):
            pause = self.next_write - time.monotonic()
            if (
                os.getenv("CORPUS_MAP_DEADLINE")
                and max(self.next_write, time.monotonic()) >= self.upload_deadline
            ):
                raise RuntimeError(
                    "GitHub upload deadline reached; resume from checkpoint handoff"
                )
            if pause > 0:
                time.sleep(pause)
            with path.open("rb") as stream:
                response = httpx.post(
                    url,
                    params={"name": path.name},
                    content=stream,
                    headers={
                        "Authorization": "Bearer " + token,
                        "Content-Type": "application/octet-stream",
                        "Content-Length": str(descriptor["bytes"]),
                    },
                    timeout=httpx.Timeout(120, connect=10),
                    follow_redirects=False,
                )
            # Space mutations, including successfully accepted claims, on each runner.
            self.next_write = time.monotonic() + 1
            if response.status_code == 201:
                result = response.json()
                if (
                    result.get("name") != path.name
                    or result.get("state") != "uploaded"
                    or result.get("size") != descriptor["bytes"]
                    or result.get("digest") != "sha256:" + descriptor["sha256"]
                ):
                    raise ValueError("GitHub upload response checksum/size mismatch")
                # When the shared repository quota is low, spread the remaining
                # writes across the workers until reset. Prediction time also counts.
                remaining = response.headers.get("x-ratelimit-remaining", "")
                reset = response.headers.get("x-ratelimit-reset", "")
                if remaining.isdecimal() and reset.isdecimal() and int(remaining) < 100:
                    workers = 20 if os.environ.get("SCOPE") == "full" else 1
                    seconds = max(0, int(reset) - time.time() + 1)
                    self.next_write = time.monotonic() + max(
                        1, min(seconds, workers * seconds / max(1, int(remaining)))
                    )
                current[path.name] = descriptor
                return descriptor
            if response.status_code == 422 and not exclusive:
                # Another attempt may have completed the same immutable bytes.
                self.cache.pop(tag, None)
                verify(self, descriptor)
                return descriptor
            headers = response.headers
            limited = response.status_code == 429 or (
                response.status_code == 403
                and (
                    "retry-after" in headers
                    or headers.get("x-ratelimit-remaining") == "0"
                    or "rate limit" in response.text.lower()
                )
            )
            if not limited:
                raise RuntimeError(
                    f"GitHub upload HTTP {response.status_code} for {path.name}"
                )
            delays = []
            if "retry-after" in headers:
                delays.append(retry_time(headers["retry-after"]))
            if (
                headers.get("x-ratelimit-remaining") == "0"
                and "x-ratelimit-reset" in headers
            ):
                delays.append(float(headers["x-ratelimit-reset"]) - time.time() + 1)
            delay = max([1, *delays]) if delays else 60 * 2**attempt
            if attempt == 4 or time.monotonic() + delay >= self.upload_deadline:
                raise RuntimeError(
                    "GitHub upload rate limit exceeds retry deadline; resume from checkpoint handoff"
                )
            time.sleep(delay)

    def get(self, descriptor, out):
        verify(self, descriptor)
        out.mkdir(parents=True, exist_ok=True)
        dest = out / safe(descriptor["name"])
        if (
            dest.is_file()
            and dest.stat().st_size == descriptor["bytes"]
            and asset(descriptor["tag"], dest) == descriptor
        ):
            return dest
        self.gh(
            "release",
            "download",
            descriptor["tag"],
            "-R",
            self.repo,
            "-p",
            dest.name,
            "-O",
            str(dest),
            "--clobber",
            check=True,
        )
        if asset(descriptor["tag"], dest) != descriptor:
            raise ValueError("downloaded bytes disagree with GitHub digest")
        return dest

    def sealed(self, tag):
        if tag in self.immutable:
            return True
        info = self.info(tag)
        if not info or info["isDraft"]:
            return False
        if info.get("isImmutable") is not True:
            raise ValueError(
                "enable immutable releases in repository settings before running the census"
            )
        self.immutable.add(tag)
        return True

    def verify_receipt(self, tag, data, out):
        # A single REST lookup per receipt keeps a 200-unit reducer within the
        # runner's API quota. Hash the receipt exactly as the Map writer did.
        doc = json.loads(
            self.gh(
                "api", f"repos/{self.repo}/releases/tags/{safe(tag)}", check=True
            ).stdout
        )
        if doc["tag_name"] != tag or doc["draft"] or doc.get("immutable") is not True:
            raise ValueError("Map release has not been sealed")
        expected = asset(tag, json_file(out, "manifest.json", data))
        for obj in doc["assets"]:
            if (
                obj["name"] == "manifest.json"
                and obj.get("digest") == "sha256:" + expected["sha256"]
                and obj["size"] == expected["bytes"]
                and obj["state"] == "uploaded"
            ):
                return
        raise ValueError("receipt differs from published Map manifest")

    def seal(self, tag):
        self.require_clean(tag)
        if not self.sealed(tag):
            self.gh(
                "release",
                "edit",
                tag,
                "-R",
                self.repo,
                "--draft=false",
                "--latest=false",
                check=True,
            )
            self.releases.pop(tag, None)
            if not self.sealed(tag):
                raise ValueError("release did not seal")
