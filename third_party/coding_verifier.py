"""Infra fixes for coding benchmark verification."""

from typing import override

from harbor.models.verifier.result import VerifierResult
from harbor.verifier.verifier import Verifier


class CodingVerifier(Verifier):
    @override
    async def verify(self) -> VerifierResult:
        if self.task.short_name == "train-fasttext":
            result = await self.environment.exec(
                command=(
                    "timeout 120 sh -c 'while lslocks -no PATH 2>/dev/null "
                    "| grep -qx /var/lib/dpkg/lock-frontend; do sleep 2; done'"
                ),
                user="root",
            )
            if result.return_code != 0:
                raise RuntimeError("dpkg lock remained occupied before verification")
        if self.task.short_name in {"qemu-alpine-ssh", "qemu-startup"}:
            # The bullseye-security index still references packages removed
            # from deb.debian.org, while the same versions remain in archive.
            result = await self.environment.exec(
                command=(
                    "sed -i "
                    "'s|http://deb.debian.org/debian-security|http://archive.debian.org/debian-security|g' "
                    "/etc/apt/sources.list"
                ),
                user="root",
            )
            if result.return_code != 0:
                raise RuntimeError(
                    f"Unable to repair bullseye-security package source: {result.stderr}"
                )
        return await super().verify()
